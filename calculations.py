import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from logger import setup_logger

logger = setup_logger()

SEGMENT_LENGTH = 10  # meters
PIXELS_PER_METER = 200  # from your calibration PDF

DEFECT_MAP = {
    "pothole": "potholes",
    "potholes": "potholes",
    "alligator crack": "cracking",
    "longitudinal crack": "cracking",
    "longitudial crack": "cracking",
    "transversal crack": "cracking",
    "transverse crack": "cracking",
    "ravelling": "raveling",
    "raveling": "raveling",
    "patch": "patchwork",
    "patching": "patchwork",
    "patchwork": "patchwork",
    "edge break": "edge_break",
    "edge crack": "edge_break",
    "upheaval": "shoving",
    "shoving": "shoving",
    "depression": "depression",
}


def _load_combined_dataframe(csv_paths):
    """Read one or more CSVs and stitch them into a single road-survey frame.

    Segments are ordered by min(object_id) so URL/argument order doesn't matter.
    If a segment's chainage restarts (its min < running max), shift it so
    chainage_km stays monotonic across the combined route.
    """
    if isinstance(csv_paths, (str, bytes, os.PathLike)):
        csv_paths = [csv_paths]

    segment_dfs = []
    for p in csv_paths:
        seg = pd.read_csv(p)
        if seg.empty:
            logger.warning(f"Segment is empty: {p}")
            continue
        seg = seg.sort_values("object_id").reset_index(drop=True)
        seg["_source"] = os.path.basename(str(p))
        segment_dfs.append(seg)

    if not segment_dfs:
        raise ValueError("No non-empty CSVs supplied")

    segment_dfs.sort(key=lambda d: d["object_id"].min())

    running_max = None
    stitched = []
    for i, seg in enumerate(segment_dfs):
        seg = seg.copy()
        seg_min = float(seg["chainage_km"].min())
        seg_max = float(seg["chainage_km"].max())
        if running_max is not None and seg_min < running_max:
            offset = running_max - seg_min + 0.001  # 1 m gap between segments
            seg["chainage_km"] = seg["chainage_km"] + offset
            seg_max += offset
            logger.info(
                f"Segment {i} chainage restarts; offset by {offset:.3f} km "
                f"(source={seg['_source'].iloc[0]})"
            )
        running_max = seg_max
        stitched.append(seg)

    df = pd.concat(stitched, ignore_index=True)
    logger.info(
        f"Stitched {len(segment_dfs)} segment(s) | rows={len(df)} | "
        f"chainage_km range=[{df['chainage_km'].min():.3f}, {df['chainage_km'].max():.3f}]"
    )
    return df


def compute_report_variables(csv_paths, output_dir="static/charts"):
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Starting report computation")
    df = _load_combined_dataframe(csv_paths)

    logger.info(f"CSV loaded | rows={len(df)}")

    # --- segment creation ---
    df["segment"] = (df["chainage_km"] * 1000 // SEGMENT_LENGTH).astype(int)

    normalized_label = df["label"].astype(str).str.strip().str.lower()
    df["defect"] = normalized_label.map(DEFECT_MAP)

    unmapped = normalized_label[df["defect"].isna()].unique()
    if len(unmapped):
        logger.warning(f"Unmapped labels skipped: {list(unmapped)}")

    df = df.dropna(subset=["defect"])
    logger.info(f"Rows after defect mapping: {len(df)}")

    # --- width handling ---
    avg_width = 4.96  # fallback if not provided
    logger.info(f"Using average road width: {avg_width} m")

    segment_area = SEGMENT_LENGTH * avg_width

    # Template uses camelCase keys; map the snake_case defect "edge_break" → "edgeBreak"
    DEFECT_KEY = {
        "potholes": "potholes",
        "raveling": "raveling",
        "patchwork": "patchwork",
        "cracking": "cracking",
        "edge_break": "edgeBreak",
    }

    results = {}
    defect_ratings = []
    chart_flags = {}

    for defect, key in DEFECT_KEY.items():
        defect_df = df[df["defect"] == defect]
        display_name = defect.replace("_", " ").title()

        if defect_df.empty:
            logger.warning(f"{defect} not detected in CSV")

            chart_flags[f"{key}ChartAvailable"] = False
            results[f"{key}Inference"] = (
                "Graphical representation is omitted as no "
                f"{defect.replace('_',' ')} was detected along the stretch."
            )

            defect_ratings.append({
                "defectName": display_name,
                "noDetections": "-",
                "good": "-",
                "fair": "-",
                "poor": "-",
                "weightage": "Not Requested",
                "_numericWeightage": None,
            })
            continue

        # --- severity per segment ---
        severity = (
            defect_df.groupby("segment")["area"]
            .sum()
            .apply(lambda a: (a / (segment_area * PIXELS_PER_METER**2)) * 100)
        )

        logger.info(f"{defect.upper()} severity values:")
        logger.info(severity.describe())

        # --- chart ---
        plt.figure()
        severity.plot(kind="bar")
        plt.ylabel("Defect Severity (%)")
        plt.xlabel("Chainage Segment")
        plt.title(f"{defect.title()} % per Chainage")
        chart_path = f"{output_dir}/{defect}.png"
        plt.tight_layout()
        plt.savefig(chart_path)
        plt.close()

        chart_flags[f"{key}ChartAvailable"] = True
        results[f"{key}Chart"] = chart_path

        # --- severity classification ---
        good = int((severity < 1).sum())
        fair = int(((severity >= 1) & (severity < 10)).sum())
        poor = int((severity >= 10).sum())
        no_det = int(df["segment"].nunique() - len(severity))

        weightage = round(
            ((no_det + good) * 3 + fair * 2 + poor) / df["segment"].nunique(), 2
        )

        logger.info(
            f"{defect.upper()} → NoDet={no_det}, Good={good}, Fair={fair}, "
            f"Poor={poor}, Weightage={weightage}"
        )

        defect_ratings.append({
            "defectName": display_name,
            "noDetections": no_det,
            "good": good,
            "fair": fair,
            "poor": poor,
            "weightage": weightage,
            "_numericWeightage": weightage,
        })

        results[f"{key}Inference"] = (
            f"The graph illustrates the detection of {defect.replace('_',' ')} "
            f"along the analyzed stretch."
        )

    numeric_weightages = [d["_numericWeightage"] for d in defect_ratings if d["_numericWeightage"] is not None]
    overall_rating = round(sum(numeric_weightages) / len(defect_ratings), 2) if numeric_weightages else 0.0

    overall_condition = (
        "Good" if overall_rating >= 2.1 else
        "Fair" if overall_rating >= 1.1 else
        "Poor"
    )

    logger.info(f"OVERALL RATING = {overall_rating} ({overall_condition})")

    # --- derived stats for the template ---
    if "chainage_km" in df.columns and len(df):
        total_length_km = round(float(df["chainage_km"].max() - df["chainage_km"].min()), 3)
    else:
        total_length_km = 0.0

    detected = [d for d in defect_ratings if d["_numericWeightage"] is not None]
    defect_types_count = len(detected)
    critical_issues_count = sum(1 for d in detected if d["poor"] and d["poor"] != "-")

    def _label_for(d):
        if d["_numericWeightage"] is None:
            return "success", "No data"
        if d["poor"]:
            return "danger", "Poor"
        if d["fair"]:
            return "warning", "Fair"
        return "success", "Good"

    top_performance = [
        {"name": d["defectName"], "location": "No critical detections"}
        for d in sorted(detected, key=lambda x: x["_numericWeightage"], reverse=True)[:3]
    ] or [{"name": "—", "location": "No defects detected"}]

    critical_issues = []
    for d in detected:
        if d["poor"] or d["fair"]:
            severity_class, severity_label = _label_for(d)
            critical_issues.append({
                "name": d["defectName"],
                "location": f"{d['poor']} poor / {d['fair']} fair segments",
                "severity": severity_class,
                "severityLabel": severity_label,
            })
    if not critical_issues:
        critical_issues = [{
            "name": "—",
            "location": "No critical issues found",
            "severity": "success",
            "severityLabel": "Good",
        }]

    # --- summary points (one per category, plus overall) ---
    def _summary(d):
        if d["_numericWeightage"] is None:
            return f"No {d['defectName'].lower()} were detected along the stretch."
        return (
            f"{d['defectName']} severity distribution: "
            f"{d['good']} good, {d['fair']} fair, {d['poor']} poor segments "
            f"(weightage {d['weightage']})."
        )

    summary_points = [_summary(d) for d in defect_ratings]
    while len(summary_points) < 5:
        summary_points.append("")

    final_rating_description = (
        f"The overall route rating of {overall_rating} indicates a "
        f"{overall_condition.lower()} pavement condition. "
        + (
            "Routine maintenance is recommended to preserve the current state."
            if overall_condition == "Good" else
            "Targeted maintenance is advised on identified fair/poor segments."
            if overall_condition == "Fair" else
            "Immediate maintenance is required across multiple defect categories."
        )
    )

    edge_break_rating = next((d for d in defect_ratings if d["defectName"] == "Edge Break"), None)
    if edge_break_rating and edge_break_rating["_numericWeightage"] is not None:
        edge_break_inference = (
            f"Edge Break observed in {edge_break_rating['poor'] + edge_break_rating['fair']} segments "
            f"({edge_break_rating['poor']} poor, {edge_break_rating['fair']} fair)."
        )
        overall_edge_condition = (
            f"Edge Break weightage is {edge_break_rating['weightage']}, classified as "
            f"{'Good' if edge_break_rating['weightage'] >= 2.1 else 'Fair' if edge_break_rating['weightage'] >= 1.1 else 'Poor'}."
        )
    else:
        edge_break_inference = "Edge Break was not detected along the analyzed stretch."
        overall_edge_condition = "The pavement is classified as Good with respect to edge break."

    absent_defects_inference = "Shoving and depression were not observed along the analyzed stretch."

    # strip internal helper key before returning
    for d in defect_ratings:
        d.pop("_numericWeightage", None)

    return {
        "formattedDate": pd.Timestamp.now().strftime("%d %B %Y"),
        "averageWidth": f"{avg_width} m",
        "overallRating": overall_rating,
        "overallCondition": overall_condition,
        "defectRatings": defect_ratings,
        "totalLength": total_length_km,
        "surveyLocation": "—",
        "defectTypesCount": defect_types_count,
        "criticalIssuesCount": critical_issues_count,
        "topPerformance": top_performance,
        "criticalIssues": critical_issues,
        "summaryPoint2": summary_points[0],
        "summaryPoint3": summary_points[1],
        "summaryPoint4": summary_points[2],
        "summaryPoint5": summary_points[3],
        "summaryPoint6": summary_points[4],
        "finalRatingDescription": final_rating_description,
        "edgeBreakInference": edge_break_inference,
        "absentDefectsInference": absent_defects_inference,
        "overallEdgeCondition": overall_edge_condition,
        **results,
        **chart_flags,
    }
