"""
FastAPI Application for AI Resume Tailor & GitHub Proof Engine
Exposes endpoints for resume tailoring, PDF generation & download, and serves the web UI.
"""

import os
import uuid
import json
import logging
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from app.github_service import fetch_all_github_repos, GitHubRepoData
from app.gemini_service import (
    extract_resume_with_vision,
    tailor_resume_with_grounding,
    create_mock_tailored_output,
    ExtractedResume,
    TailoredResumeOutput
)
from app.pdf_service import generate_ats_pdf, PDF_OUTPUT_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("main")

app = FastAPI(
    title="AI Resume Tailor & GitHub Proof Engine",
    description="Multimodal ATS resume tailor grounded strictly in GitHub repository code & README proof.",
    version="1.0.0"
)

# Enable CORS for easy cross-origin if needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
UPLOADS_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "uploads"))
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(PDF_OUTPUT_DIR, exist_ok=True)

# Static and Templates
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# In-memory store for generated resumes {resume_id: {filepath, data}}
RESUME_STORE = {}


@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    """Renders the single page UI."""
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY"))
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"has_gemini_key": has_gemini_key}
    )


@app.get("/api/health")
async def health_check():
    """Health and configuration check."""
    return {
        "status": "healthy",
        "gemini_api_key_configured": bool(os.getenv("GEMINI_API_KEY")),
        "github_token_configured": bool(os.getenv("GITHUB_TOKEN")),
        "pdf_engine": "ReportLab 5.x",
        "vision_models": ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]
    }


@app.post("/api/tailor")
async def tailor_resume_endpoint(
    resume_file: Optional[UploadFile] = File(None),
    job_description: str = Form(...),
    github_urls: str = Form(""),  # comma-separated or JSON list
    gemini_api_key: Optional[str] = Form(None),
    demo_mode: bool = Form(False)
):
    """
    Main pipeline endpoint:
    1. Parses GitHub project URLs & fetches READMEs/metadata.
    2. Uses Gemini Vision to extract resume JSON from uploaded file (PDF/Image).
    3. Prompts Gemini to tailor bullets grounded strictly in GitHub proof & JD.
    4. Compiles ATS-compliant single-column PDF.
    5. Returns structured comparison & download URL.
    """
    logger.info("Received resume tailoring request.")

    # 1. Parse GitHub URLs
    parsed_urls: List[str] = []
    if github_urls:
        try:
            urls_json = json.loads(github_urls)
            if isinstance(urls_json, list):
                parsed_urls = [str(u).strip() for u in urls_json if str(u).strip()]
        except json.JSONDecodeError:
            parsed_urls = [u.strip() for u in github_urls.split(",") if u.strip()]

    # Fetch GitHub repositories
    logger.info(f"Fetching GitHub repositories for URLs: {parsed_urls}")
    github_repos: List[GitHubRepoData] = []
    if parsed_urls:
        github_repos = await fetch_all_github_repos(parsed_urls)

    active_api_key = gemini_api_key.strip() if gemini_api_key else os.getenv("GEMINI_API_KEY")

    # If demo mode requested or no resume file provided or no API key, use rich demonstration mock
    if demo_mode or (not active_api_key and not resume_file):
        logger.info("Operating in Demo / Proof of Concept mode.")
        tailored_output = create_mock_tailored_output(job_description, github_repos)
        resume_id = uuid.uuid4().hex[:12]
        pdf_path = generate_ats_pdf(tailored_output, f"tailored_{resume_id}.pdf")
        RESUME_STORE[resume_id] = {
            "pdf_path": pdf_path,
            "data": tailored_output.model_dump()
        }
        return JSONResponse(content={
            "success": True,
            "resume_id": resume_id,
            "is_demo": True,
            "pdf_download_url": f"/api/download-pdf/{resume_id}",
            "tailored_data": tailored_output.model_dump(),
            "github_repos": [r.model_dump() for r in github_repos]
        })

    if not resume_file:
        raise HTTPException(
            status_code=400,
            detail="A resume file (PDF, PNG, JPG) is required unless running in demo mode."
        )

    if not active_api_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is not configured. Please supply an API key in the UI field or add it to .env."
        )

    # Validate file type
    file_bytes = await resume_file.read()
    filename = resume_file.filename.lower() if resume_file.filename else "resume.pdf"
    
    mime_type = "application/pdf"
    if filename.endswith(".png"):
        mime_type = "image/png"
    elif filename.endswith(".jpg") or filename.endswith(".jpeg"):
        mime_type = "image/jpeg"
    elif filename.endswith(".webp"):
        mime_type = "image/webp"
    elif filename.endswith(".pdf"):
        mime_type = "application/pdf"
    else:
        # Fallback to header or default
        mime_type = resume_file.content_type or "application/pdf"

    try:
        # 2. Extract with Gemini Vision
        logger.info(f"Extracting resume data using Gemini Vision ({mime_type}, {len(file_bytes)} bytes)...")
        extracted_resume = await extract_resume_with_vision(
            file_bytes=file_bytes,
            mime_type=mime_type,
            api_key=active_api_key
        )
        logger.info(f"Extracted resume for candidate: {extracted_resume.contact_info.name}")

        # 3. Ground and Tailor with Gemini
        logger.info("Tailoring resume against Job Description and GitHub README proof...")
        tailored_output = await tailor_resume_with_grounding(
            resume=extracted_resume,
            job_description=job_description,
            github_repos=github_repos,
            api_key=active_api_key
        )

        # 4. Compile PDF
        resume_id = uuid.uuid4().hex[:12]
        pdf_path = generate_ats_pdf(tailored_output, f"tailored_{resume_id}.pdf")
        RESUME_STORE[resume_id] = {
            "pdf_path": pdf_path,
            "data": tailored_output.model_dump()
        }

        return JSONResponse(content={
            "success": True,
            "resume_id": resume_id,
            "is_demo": False,
            "pdf_download_url": f"/api/download-pdf/{resume_id}",
            "tailored_data": tailored_output.model_dump(),
            "github_repos": [r.model_dump() for r in github_repos]
        })

    except Exception as e:
        logger.exception("Error during resume tailoring pipeline:")
        raise HTTPException(
            status_code=500,
            detail=f"Tailoring failed: {str(e)}"
        )


@app.get("/api/download-pdf/{resume_id}")
async def download_pdf_endpoint(resume_id: str):
    """Downloads the server-side generated ATS PDF."""
    entry = RESUME_STORE.get(resume_id)
    if not entry or not os.path.exists(entry.get("pdf_path", "")):
        # Look in directory for matching file
        potential_file = os.path.join(PDF_OUTPUT_DIR, f"tailored_{resume_id}.pdf")
        if os.path.exists(potential_file):
            return FileResponse(
                path=potential_file,
                media_type="application/pdf",
                filename=f"tailored_resume_{resume_id}.pdf"
            )
        raise HTTPException(status_code=404, detail="Tailored PDF not found or expired.")

    return FileResponse(
        path=entry["pdf_path"],
        media_type="application/pdf",
        filename=f"tailored_resume_{resume_id}.pdf"
    )
