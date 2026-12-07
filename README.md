# AI Resume Tailor & GitHub Proof Engine (`ProofEngine`)

An AI-powered, multimodal ATS resume tailor and technical proof engine built with **FastAPI**, **Google Gemini Vision (`google-genai`)**, **GitHub's REST API**, and **ReportLab**.

Unlike generic LLM resume rewriters that fabricate buzzwords or invent metrics, **ProofEngine** enforces strict **anti-hallucination guardrails** by grounding project and technical claims in actual repository metadata, detected programming languages, and cleaned `README.md` documentation fetched from your public GitHub repositories.

---

## Table of Contents

- [Core Features](#core-features)
- [How the Pipeline Works](#how-the-pipeline-works)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Configuration (`.env`)](#configuration-env)
- [Running the Application](#running-the-application)
- [Using the Web UI & Demo Mode](#using-the-web-ui--demo-mode)
- [API Reference](#api-reference)
- [Anti-Hallucination & ATS Design Notes](#anti-hallucination--ats-design-notes)
- [Troubleshooting & Known Limitations](#troubleshooting--known-limitations)

---

## Core Features

1. **Multimodal Resume Extraction (Gemini Vision)**
   - Accepts resumes uploaded as **PDF**, **PNG**, **JPG/JPEG**, or **WEBP**.
   - Sends raw document bytes directly to Gemini's multimodal Vision API (`temperature=0.1`, JSON output mode) to extract structured `ExtractedResume` data: contact info, summary, skills, work history, projects, education, and certifications.
   - Automatically cascades across Gemini models (`gemini-2.5-flash` → `gemini-2.0-flash` → `gemini-1.5-flash`) for resilience.

2. **Asynchronous GitHub Proof Engine**
   - Parses multiple GitHub URL formats (`https://github.com/owner/repo`, `github.com/owner/repo`, `.git`, `/tree/...`) concurrently via `httpx` and `asyncio`.
   - Fetches repository description, primary language, full `/languages` breakdown, repository topics, star count, and raw `README.md` (with automatic fallback to `raw.githubusercontent.com`).
   - Strips markdown noise—embedded `data:image/...;base64` strings, HTML comments, `img.shields.io` / `badge.fury.io` badges, and excessive whitespace—and caps each README at 8,000 characters for high-signal prompt grounding.

3. **Strict Anti-Hallucination Tailoring & Skill Gap Analysis**
   - Correlates the extracted resume, target Job Description (JD), and verified GitHub repository data (`temperature=0.2`, JSON output mode).
   - Rewrites work and project bullets using the **Google XYZ formula** (*"Accomplished [X], as measured by [Y], by doing [Z]"*) while forbidding fabricated employers, degrees, tools, or fake business metrics.
   - Outputs an honest **ATS Match Score (0–100%)**, a concise fit summary, **Matching Skills**, **Missing Skills** (genuine gaps not found in the resume or GitHub repos), categorized technical skills, and actionable **ATS Tips**.

4. **Interactive 3-Step Web Dashboard**
   - **Step 1 (Input & Proof):** Drag-and-drop resume uploader, dynamic GitHub URL list with quick presets, target JD input with sample JD loader, and an optional per-request Gemini API key override.
   - **Step 2 (Processing Engine):** Live multi-stage pipeline indicator and terminal-style status log.
   - **Step 3 (Tailored ATS & PDF):** Circular match score gauge, verified GitHub repository cards, skill gap chips, **Side-by-Side Diff Viewer** (original vs. rewritten bullets with impact tags and GitHub proof sources), **Full Document View**, one-click **Copy Tailored JSON**, and **Download ATS PDF**.

5. **Server-Side Single-Column ATS PDF Generator**
   - Uses **ReportLab** (`US Letter`, 0.5-inch margins, standard `Helvetica` typography) to produce a single-column PDF with selectable vector text, clickable mailto/URL links, and clean section dividers optimized for ATS parsers.

---

## How the Pipeline Works

```
┌────────────────────┐     ┌─────────────────────────┐     ┌──────────────────────────┐
│  Resume Upload     │────▶│  Gemini Vision Parser   │────▶│  ExtractedResume JSON    │
│ (PDF/PNG/JPG/WEBP) │     │  (2.5 -> 2.0 -> 1.5)    │     └─────────────┬────────────┘
└────────────────────┘     └─────────────────────────┘                   │
                                                                         ▼
┌────────────────────┐     ┌─────────────────────────┐     ┌──────────────────────────┐
│  GitHub Repo URLs  │────▶│  Async GitHub Service   │────▶│  Gemini Proof & Tailor   │
└────────────────────┘     │  (Metadata, Langs,      │     │  (+ Target Job Desc)     │
                           │   Cleaned README.md)    │     └─────────────┬────────────┘
                           └─────────────────────────┘                   │
                                                                         ▼
┌────────────────────┐     ┌─────────────────────────┐     ┌──────────────────────────┐
│  Downloadable PDF  │◀────│  ReportLab ATS Builder  │◀────│  TailoredResumeOutput    │
│  & Diff Dashboard  │     │  (Single-Column Letter) │     │  (Match, Diffs, Tips)    │
└────────────────────┘     └─────────────────────────┘     └──────────────────────────┘
```

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Web Framework** | `FastAPI` (`>=0.115.0`), `Uvicorn` (`>=0.30.0`) | Async REST API, file upload handling, and static/template serving |
| **AI & Vision** | `google-genai` (`>=1.0.0`) | Multimodal resume parsing and grounded ATS tailoring |
| **Data Validation** | `Pydantic` (`>=2.7.0`) | Strict JSON schemas for extracted and tailored resume payloads |
| **GitHub Client** | `httpx` (`>=0.27.0`) | Async GitHub REST API & `raw.githubusercontent.com` requests |
| **PDF Engine** | `ReportLab` (`>=4.2.0`) | Single-column, ATS-compatible vector PDF generation |
| **Frontend UI** | `Jinja2`, Tailwind CSS (CDN), Lucide Icons | 3-step interactive wizard, diff viewer, and full resume preview |
| **Configuration** | `python-dotenv`, `python-multipart` | `.env` environment loading and `multipart/form-data` parsing |

---

## Project Structure

```text
AI_resume_enhancer/
├── app/
│   ├── main.py                  # FastAPI entry point, routes, CORS, and in-memory RESUME_STORE
│   ├── gemini_service.py        # Gemini Vision extraction, grounded tailoring, and demo mock generator
│   ├── github_service.py        # GitHub URL parsing, async REST fetching, and README noise cleaning
│   ├── pdf_service.py           # ReportLab single-column ATS PDF compiler
│   ├── schemas/
│   │   ├── github_repo.py       # GitHubRepoData Pydantic model
│   │   └── resume.py            # ExtractedResume & TailoredResumeOutput Pydantic schemas
│   └── templates/
│       └── index.html           # Single-page Tailwind CSS + vanilla JS 3-step wizard UI
├── uploads/                     # Created at runtime for upload & PDF artifact directories
│   └── generated_pdfs/          # Server-side compiled ATS PDFs (tailored_<resume_id>.pdf)
├── .env                         # Local environment secrets (ignored by git via *.env)
├── .gitignore                   # Ignores *.env files
├── requirements.txt             # Python package dependencies
└── README.md                    # Project documentation
```

---

## Prerequisites

- **Python 3.11+** (recommended)
- **Google Gemini API Key** from [Google AI Studio](https://aistudio.google.com/) *(optional if testing with Demo Mode or supplying a key directly in the UI)*
- **GitHub Personal Access Token** *(optional, recommended to raise GitHub REST API rate limits from 60 to 5,000 requests/hour)*

---

## Installation & Setup

1. **Navigate to the project directory:**
   ```bash
   cd AI_resume_enhancer
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Configuration (`.env`)

Create a `.env` file in the project root (note that `*.env` is excluded in `.gitignore`). The application loads `.env` on startup via `python-dotenv`.

```env
# Required for live Gemini Vision extraction and tailoring (optional in Demo Mode)
GEMINI_API_KEY=your_google_gemini_api_key_here

# Optional: Increases GitHub REST API rate limits and avoids HTTP 403 throttling
# GITHUB_TOKEN=ghp_your_github_personal_access_token_here

# Optional server host/port reference values
HOST=127.0.0.1
PORT=8000
```

> **Security Tip:** Users can also enter a temporary `GEMINI_API_KEY` directly in the **Custom Gemini API Key (Optional Override)** accordion in the web UI without modifying `.env`.

---

## Running the Application

Start the FastAPI server with Uvicorn from the repository root:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Once running, open:
- **Web Interface:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Swagger UI (OpenAPI):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## Using the Web UI & Demo Mode

### Live Tailoring Flow
1. Upload your existing resume (`PDF`, `PNG`, `JPG`, `JPEG`, or `WEBP`) via click or drag-and-drop.
2. Add one or more public GitHub repository URLs (click **Add URL** to attach multiple projects).
3. Paste the target **Job Description** (or click **Sample JD** to populate an example backend engineering role).
4. Ensure `GEMINI_API_KEY` is configured in `.env` or enter a key under **Custom Gemini API Key (Optional Override)**.
5. Click **Tailor Resume & Verify Proof**.
6. Review your ATS Match Score, Skill Gap matrix, Side-by-Side Diffs, Full Document Preview, and download the compiled ATS PDF.

### Instant Demo Mode (No API Key or File Required)
- Click **Test With Demo Data** (or click **Load Sample Preset** and submit without a file/API key) to run the demo generator (`create_mock_tailored_output`).
- Demo Mode still queries live GitHub repositories for any URLs entered in the form and compiles a real downloadable PDF via ReportLab.

---

## API Reference

### 1. `GET /`
Serves the single-page web UI (`app/templates/index.html`) and passes `has_gemini_key` status to the header badge.

### 2. `GET /api/health`
Returns service health and configuration status.

**Example Response:**
```json
{
  "status": "healthy",
  "gemini_api_key_configured": true,
  "github_token_configured": false,
  "pdf_engine": "ReportLab 5.x",
  "vision_models": [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash"
  ]
}
```

### 3. `POST /api/tailor`
Runs the full extraction, GitHub verification, tailoring, and PDF compilation pipeline.

**Content-Type:** `multipart/form-data`

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `resume_file` | File | Conditional | Resume file (`PDF`, `PNG`, `JPG`, `WEBP`). Required unless `demo_mode=true` (or running without both file & API key). |
| `job_description` | String | Yes | Target job description text. |
| `github_urls` | String | No | JSON array string (e.g. `["https://github.com/owner/repo"]`) or comma-separated URLs. |
| `gemini_api_key` | String | No | Per-request Gemini API key overriding `GEMINI_API_KEY` from `.env`. |
| `demo_mode` | Boolean | No | Defaults to `false`. Set to `true` to generate realistic sample tailored data without calling Gemini. |

**Example `curl` Request:**
```bash
curl -X POST http://127.0.0.1:8000/api/tailor \
  -F "resume_file=@/path/to/resume.pdf" \
  -F "job_description=Looking for a Senior Python Backend Engineer with FastAPI and PostgreSQL experience." \
  -F 'github_urls=["https://github.com/tiangolo/fastapi"]'
```

**Example Response:**
```json
{
  "success": true,
  "resume_id": "a1b2c3d4e5f6",
  "is_demo": false,
  "pdf_download_url": "/api/download-pdf/a1b2c3d4e5f6",
  "tailored_data": {
    "match_score": 88,
    "match_summary": "...",
    "matching_skills": ["Python", "FastAPI"],
    "missing_skills": ["Kubernetes"],
    "contact_info": { "...": "..." },
    "tailored_summary": "...",
    "skills_categorized": { "...": [] },
    "tailored_work_history": [],
    "tailored_projects": [],
    "tailored_education": [],
    "tailored_certifications": [],
    "ats_tips": []
  },
  "github_repos": [
    {
      "url": "https://github.com/tiangolo/fastapi",
      "owner": "tiangolo",
      "repo": "fastapi",
      "title": "tiangolo/fastapi",
      "status": "success"
    }
  ]
}
```

### 4. `GET /api/download-pdf/{resume_id}`
Streams the generated ATS PDF (`tailored_resume_{resume_id}.pdf`) with `media_type="application/pdf"`. Looks up `RESUME_STORE` in memory and falls back to `uploads/generated_pdfs/tailored_{resume_id}.pdf` on disk.

---

## Anti-Hallucination & ATS Design Notes

- **Grounded Prompting:** `tailor_resume_with_grounding` explicitly prohibits inventing employers, degrees, tools, frameworks, or fabricated revenue/user numbers not present in either the extracted resume or verified GitHub READMEs.
- **ATS-First PDF Layout:** `pdf_service.py` intentionally avoids multi-column layouts, embedded rasterized text, custom icon fonts, or decorative graphics that commonly break legacy Applicant Tracking Systems. All text is escaped with `html.escape` before ReportLab paragraph rendering.
- **Signal-to-Noise README Cleaning:** `clean_readme_content` strips base64 image payloads, HTML comments, and shield badges so Gemini focuses purely on architecture, dependencies, and engineering decisions.

---

## Troubleshooting & Known Limitations

- **GitHub API Rate Limit (`403`):** Unauthenticated GitHub REST API requests are limited to 60 requests/hour per IP. Add `GITHUB_TOKEN` to `.env` if you encounter rate-limit errors.
- **Private Repositories (`404`):** Without a `GITHUB_TOKEN` scoped to the repository, private GitHub repositories return `404` and cannot be grounded.
- **Ephemeral In-Memory Store:** `RESUME_STORE` is stored in memory, though `/api/download-pdf/{resume_id}` falls back to files persisted in `uploads/generated_pdfs/`. Note that generated PDFs remain on disk until manually cleaned up.
- **Model Availability:** If a Gemini model is unavailable or rate-limited for your key, `gemini_service.py` automatically falls back through `gemini-2.5-flash`, `gemini-2.0-flash`, and `gemini-1.5-flash`.
