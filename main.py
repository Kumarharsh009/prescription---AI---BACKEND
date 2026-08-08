from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from roboflow_service import analyze_prescription
from database import save_analysis, list_analyses, database_status
from gemini_service import enhance_analysis


# ============================================================
# FastAPI
# ============================================================

app = FastAPI(
    title="AI Prescription Intelligence",
    description="AI-powered prescription analysis using Roboflow and OCR",
    version="1.0.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Upload directory
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# Home
# ============================================================

@app.get("/")
def home():

    return {
        "message": "AI Prescription Intelligence API",
        "status": "running"
    }


# ============================================================
# Analyze prescription
# ============================================================

@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...)
):

    # --------------------------------------------------------
    # Generate unique filename
    # --------------------------------------------------------

    extension = Path(
        file.filename
    ).suffix

    saved_filename = (
        f"{uuid4()}{extension}"
    )

    file_path = (
        UPLOAD_DIR /
        saved_filename
    )

    # --------------------------------------------------------
    # Save uploaded image
    # --------------------------------------------------------

    contents = await file.read()

    with open(
        file_path,
        "wb"
    ) as output_file:

        output_file.write(contents)

    # --------------------------------------------------------
    # Analyze prescription
    #
    # analyze_prescription() is a blocking, CPU/IO-heavy task
    # (OCR + multiple model inferences). We run it in a
    # threadpool so the async event loop stays responsive when
    # multiple requests come in at once.
    # --------------------------------------------------------

    result = await run_in_threadpool(
        analyze_prescription,
        file_path
    )

    # --------------------------------------------------------
    # Add upload information
    # --------------------------------------------------------

    result["original_filename"] = (
        file.filename
    )

    result["saved_file"] = (
        saved_filename
    )

    # --------------------------------------------------------
    # Persist to MongoDB (best effort)
    # --------------------------------------------------------

    inserted_id = save_analysis(
        result
    )

    result["db_status"] = {
        "connected": inserted_id is not None
    }

    if inserted_id is not None:
        result["db_id"] = inserted_id

    # --------------------------------------------------------
    # Gemini enhancement (best effort)
    # --------------------------------------------------------

    gemini_result = await run_in_threadpool(
        enhance_analysis,
        result
    )

    result["ai_summary"] = gemini_result.get("result")
    result["ai_summary_success"] = bool(
        gemini_result.get("success")
    )

    if not gemini_result.get("success"):
        result["ai_summary_error"] = (
            gemini_result.get("reason")
        )

    return result


# ============================================================
# Database status
# ============================================================

@app.get("/api/database-status")
def database_info():

    return database_status()


# ============================================================
# History (recent analyses)
# ============================================================

@app.get("/api/history")
def history(
    limit: int = 20
):

    limit = max(1, min(limit, 100))

    records = list_analyses(
        limit=limit
    )

    return {
        "count": len(records),
        "records": records
    }
