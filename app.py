from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from jinja2 import Environment, FileSystemLoader
from weasyprint import HTML
from calculations import compute_report_variables
from logger import setup_logger
from urllib.parse import urlparse, unquote
from urllib.request import Request as URLRequest, urlopen
from urllib.error import HTTPError, URLError
from typing import List
import boto3
from botocore.exceptions import BotoCoreError, ClientError
import os
import tempfile
import time

logger = setup_logger()

app = FastAPI()

env = Environment(loader=FileSystemLoader("templates"))
os.makedirs("output", exist_ok=True)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()

    logger.info(
        f"Incoming request | "
        f"Method={request.method} "
        f"Path={request.url.path} "
        f"Query={dict(request.query_params)}"
    )

    response = await call_next(request)

    duration = (time.time() - start_time) * 1000
    logger.info(
        f"Request completed | "
        f"Status={response.status_code} "
        f"Duration={duration:.2f}ms"
    )

    return response


_s3_client = None


def _get_s3_client():
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client("s3")
    return _s3_client


def _fetch_s3(parsed) -> bytes:
    bucket = parsed.netloc
    key = unquote(parsed.path.lstrip("/"))
    if not bucket or not key:
        raise HTTPException(
            status_code=400,
            detail="s3 URL must be s3://<bucket>/<key>",
        )

    logger.info(f"Downloading CSV from S3 | bucket={bucket} key={key}")
    try:
        obj = _get_s3_client().get_object(Bucket=bucket, Key=key)
        return obj["Body"].read()
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "ClientError")
        logger.error(f"S3 error fetching CSV: {code} | {e}")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch CSV from S3 ({code})",
        )
    except BotoCoreError as e:
        logger.error(f"BotoCore error fetching CSV: {e}")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch CSV from S3 ({e})",
        )


def _fetch_http(csv_url: str) -> bytes:
    logger.info(f"Downloading CSV from URL: {csv_url}")
    req = URLRequest(csv_url, headers={"User-Agent": "road-report-api/1.0"})
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.read()
    except HTTPError as e:
        logger.error(f"HTTP error fetching CSV: {e.code} {e.reason}")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch CSV ({e.code} {e.reason})",
        )
    except URLError as e:
        logger.error(f"URL error fetching CSV: {e.reason}")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch CSV ({e.reason})",
        )


def _download_csv(csv_url: str) -> str:
    parsed = urlparse(csv_url)
    scheme = parsed.scheme.lower()

    if scheme == "s3":
        data = _fetch_s3(parsed)
    elif scheme in ("http", "https"):
        data = _fetch_http(csv_url)
    else:
        raise HTTPException(
            status_code=400,
            detail="csv_url must be an s3://, http://, or https:// URL",
        )

    fd, tmp_path = tempfile.mkstemp(suffix=".csv", dir="output")
    with os.fdopen(fd, "wb") as f:
        f.write(data)

    logger.info(f"CSV saved to {tmp_path} | bytes={len(data)}")
    return tmp_path


@app.get("/generate-report")
def generate_report(
    csv_url: List[str] = Query(
        ...,
        description=(
            "One or more s3://, http://, or https:// URLs of CSV files. "
            "Pass repeatedly for multi-segment surveys: "
            "?csv_url=A&csv_url=B&csv_url=C"
        ),
    )
):
    logger.info(f"Generate report endpoint hit | segments={len(csv_url)}")

    csv_paths: List[str] = []
    try:
        for url in csv_url:
            csv_paths.append(_download_csv(url))

        context = compute_report_variables(csv_paths)
    finally:
        for p in csv_paths:
            try:
                os.remove(p)
            except OSError:
                logger.warning(f"Could not remove temp CSV: {p}")

    logger.info("Rendering HTML template")
    template = env.get_template("report.html")
    rendered_html = template.render(**context)

    pdf_path = "output/road_report.pdf"
    logger.info("Generating PDF via WeasyPrint")

    HTML(string=rendered_html, base_url=".").write_pdf(pdf_path)

    logger.info(f"PDF generated successfully at: {pdf_path}")

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename="Road_Survey_Report.pdf"
    )
