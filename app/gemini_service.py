"""
Gemini Service for AI Resume Tailor & GitHub Proof Engine
Uses Google's google-genai SDK to:
1. Extract structured resume information from multimodal inputs (PDF / JPG / PNG) using Gemini Vision.
2. Ground and tailor bullet points against the Job Description and verified GitHub README context.
3. Enforce strict anti-hallucination constraints so no fake experience or skills are introduced.
"""

import os
import json
import logging
import re
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

from app.github_service import GitHubRepoData

logger = logging.getLogger(__name__)

# Preferred model sequence
GEMINI_MODELS = ["gemini-3.5-flash-lite","gemini-3.6-flash","gemini-3.5-flash","gemini-3.6-flash","gemini-2.5-flash","gemini-2.0-flash","gemini-1.5-flash"]


class ContactInfo(BaseModel):
    name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    linkedin: str = ""
    github: str = ""
    portfolio: str = ""


class WorkExperienceItem(BaseModel):
    company: str = ""
    role: str = ""
    location: str = ""
    start_date: str = ""
    end_date: str = ""
    bullets: List[str] = Field(default_factory=list)


class ProjectItem(BaseModel):
    name: str = ""
    description: str = ""
    tech_stack: List[str] = Field(default_factory=list)
    bullets: List[str] = Field(default_factory=list)
    link: Optional[str] = ""


class EducationItem(BaseModel):
    institution: str = ""
    degree: str = ""
    field_of_study: str = ""
    graduation_date: str = ""
    gpa: Optional[str] = ""


class ExtractedResume(BaseModel):
    contact_info: ContactInfo = Field(default_factory=ContactInfo)
    summary: str = ""
    skills: List[str] = Field(default_factory=list)
    work_history: List[WorkExperienceItem] = Field(default_factory=list)
    projects: List[ProjectItem] = Field(default_factory=list)
    education: List[EducationItem] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)


class TailoredWorkBullet(BaseModel):
    original: str
    tailored: str
    impact_tag: str = "ATS Optimized"


class TailoredWorkExperience(BaseModel):
    company: str
    role: str
    location: str = ""
    start_date: str = ""
    end_date: str = ""
    bullets: List[TailoredWorkBullet] = Field(default_factory=list)


class TailoredProjectBullet(BaseModel):
    original: Optional[str] = ""
    tailored: str
    proof_source: str = "GitHub Verified"


class TailoredProject(BaseModel):
    name: str
    role_or_repo: str = ""
    link: Optional[str] = ""
    tech_stack: List[str] = Field(default_factory=list)
    github_grounded: bool = False
    bullets: List[TailoredProjectBullet] = Field(default_factory=list)


class TailoredResumeOutput(BaseModel):
    match_score: int = Field(ge=0, le=100)
    match_summary: str
    matching_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    contact_info: ContactInfo
    tailored_summary: str
    skills_categorized: Dict[str, List[str]] = Field(default_factory=dict)
    tailored_work_history: List[TailoredWorkExperience] = Field(default_factory=list)
    tailored_projects: List[TailoredProject] = Field(default_factory=list)
    tailored_education: List[EducationItem] = Field(default_factory=list)
    tailored_certifications: List[str] = Field(default_factory=list)
    ats_tips: List[str] = Field(default_factory=list)


def clean_json_response(raw_text: str) -> str:
    """Strips markdown code fence blocks ```json ... ``` if present."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def get_gemini_client(api_key: Optional[str] = None):
    """Initializes and returns the google-genai client."""
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY is not configured. Please supply an API key in the request or .env.")
    if genai is None:
        raise ImportError("google-genai is not installed. Run `pip install google-genai`.")
    return genai.Client(api_key=key)


async def extract_resume_with_vision(
    file_bytes: bytes,
    mime_type: str,
    api_key: Optional[str] = None
) -> ExtractedResume:
    """
    Multimodal Vision Extraction using Gemini.
    Accepts PDF or Image (JPEG/PNG/WEBP) bytes and extracts structured JSON.
    """
    client = get_gemini_client(api_key)

    extraction_prompt = """
You are an expert document parser and resume auditor.
Extract ALL information from this resume document into a strict, well-formed JSON object matching this schema:
{
  "contact_info": {
    "name": "Full Name",
    "email": "email address",
    "phone": "phone number",
    "location": "City, State or Country",
    "linkedin": "LinkedIn profile URL or handle",
    "github": "GitHub profile URL or handle",
    "portfolio": "Personal site or portfolio URL"
  },
  "summary": "Existing summary or professional statement, if any",
  "skills": ["Skill1", "Skill2", "Skill3"],
  "work_history": [
    {
      "company": "Company Name",
      "role": "Job Title",
      "location": "Location or Remote",
      "start_date": "e.g. Jun 2022",
      "end_date": "e.g. Present",
      "bullets": [
        "Full original bullet point 1",
        "Full original bullet point 2"
      ]
    }
  ],
  "projects": [
    {
      "name": "Project Name",
      "description": "Short description",
      "tech_stack": ["Tech1", "Tech2"],
      "bullets": [
        "Original bullet point 1"
      ],
      "link": "URL if available"
    }
  ],
  "education": [
    {
      "institution": "University / College",
      "degree": "Degree (e.g. B.S. in Computer Science)",
      "field_of_study": "Major / Field",
      "graduation_date": "e.g. May 2023",
      "gpa": "e.g. 3.8/4.0 if listed"
    }
  ],
  "certifications": ["Certification 1", "Certification 2"]
}

Guidelines:
- Extract real text verbatim without making up any dates, companies, or details.
- If a section is missing from the document, provide an empty list or string.
- Return ONLY the pure JSON object without markdown formatting or preamble.
"""

    part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)

    last_error = None
    for model_name in GEMINI_MODELS:
        try:
            logger.info(f"Attempting resume extraction with model {model_name}...")
            response = client.models.generate_content(
                model=model_name,
                contents=[part, extraction_prompt],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json"
                )
            )
            raw_json = clean_json_response(response.text)
            parsed_data = json.loads(raw_json)
            return ExtractedResume.model_validate(parsed_data)
        except Exception as e:
            logger.warning(f"Extraction failed with model {model_name}: {e}")
            last_error = e

    raise RuntimeError(f"All Gemini models failed to extract resume: {last_error}")


async def tailor_resume_with_grounding(
    resume: ExtractedResume,
    job_description: str,
    github_repos: List[GitHubRepoData],
    api_key: Optional[str] = None
) -> TailoredResumeOutput:
    """
    Grounding & ATS Tailoring Engine.
    Correlates extracted resume + Job Description + GitHub README proof.
    Enforces strict anti-hallucination constraint.
    """
    client = get_gemini_client(api_key)

    # Format GitHub context cleanly
    github_context_blocks = []
    for repo in github_repos:
        if repo.status == "success":
            block = (
                f"### Repository: {repo.title}\n"
                f"- URL: {repo.url}\n"
                f"- Primary Language: {repo.primary_language}\n"
                f"- Detected Languages: {', '.join(repo.languages)}\n"
                f"- Topics: {', '.join(repo.topics)}\n"
                f"- Description: {repo.description}\n"
                f"- README Documentation:\n{repo.readme_content}\n"
            )
            github_context_blocks.append(block)
        else:
            github_context_blocks.append(f"### Repository: {repo.url} (Failed to fetch: {repo.error_message})\n")

    github_context_str = "\n".join(github_context_blocks) if github_context_blocks else "No GitHub repositories provided."

    tailoring_prompt = f"""
You are an elite, hyper-accurate ATS Resume Architect and Technical Proof Engine.

### INPUT 1: CANDIDATE'S ORIGINAL RESUME (EXTRACTED JSON)
{resume.model_dump_json(indent=2)}

### INPUT 2: TARGET JOB DESCRIPTION
{job_description}

### INPUT 3: VERIFIED GITHUB REPOSITORIES (README & CODE PROOF)
{github_context_str}

----------------------------------------------------------------------
### CRITICAL ANTI-HALLUCINATION & GROUNDING DIRECTIVES:
1. ZERO HALLUCINATIONS: You MUST NEVER invent or fabricate past employers, degrees, tools, frameworks, architectures, or metrics not grounded in either the original resume or the verified GitHub READMEs.
2. GITHUB PROOF GROUNDING: For candidate projects (or projects matching the provided GitHub URLs), write compelling bullet points that highlight REAL architectural patterns, technical decisions, APIs, and libraries documented in the GitHub README. For example, if the README proves the project uses "Redis pub/sub for real-time messaging and Dockerized FastAPI", include that exact verified tech stack.
3. ATS OPTIMIZATION: Transform passive phrasing into powerful, high-impact bullet points following the Google "XYZ Formula" (Accomplished [X], as measured by [Y], by doing [Z]). Incorporate relevant keywords from the Job Description ONLY where the candidate actually demonstrated relevant skill.
4. METRICS INTEGRITY: Do not manufacture fake revenue numbers (e.g. "$5M in ARR") or fake user numbers unless hinted at in the original resume or repo. Instead, emphasize technical scale, test coverage, latency improvements, modularity, automation, and reliability.
5. SKILL GAP ANALYSIS: Honestly calculate a Match Score (0-100%). List genuine matching skills and acknowledge genuine missing skills/requirements from the Job Description.

----------------------------------------------------------------------
### REQUIRED OUTPUT FORMAT:
Return a single valid JSON object strictly matching this schema:
{{
  "match_score": 85,
  "match_summary": "Concise 2-3 sentence overview assessing candidate fit for this role and highlighting strongest technical intersections.",
  "matching_skills": ["Python", "FastAPI", "Docker", "AsyncIO", "PostgreSQL"],
  "missing_skills": ["Kubernetes", "AWS DynamoDB"],
  "contact_info": {resume.contact_info.model_dump_json()},
  "tailored_summary": "2-3 sentence impactful ATS professional summary emphasizing candidate strengths aligned with target JD.",
  "skills_categorized": {{
    "Languages": ["Python", "TypeScript", "SQL"],
    "Frameworks & Libraries": ["FastAPI", "React", "Pydantic", "Tailwind CSS"],
    "Cloud & DevOps": ["Docker", "GitHub Actions", "CI/CD"],
    "Databases & Tools": ["PostgreSQL", "Redis", "Git", "Postman"]
  }},
  "tailored_work_history": [
    {{
      "company": "Company Name",
      "role": "Tailored ATS Role Title",
      "location": "Location",
      "start_date": "Start Date",
      "end_date": "End Date",
      "bullets": [
        {{
          "original": "The original bullet point text from resume",
          "tailored": "The rewritten, high-impact ATS optimized bullet point",
          "impact_tag": "e.g. 'Action & Metric Added' or 'Keyword Optimization' or 'Architecture Clarified'"
        }}
      ]
    }}
  ],
  "tailored_projects": [
    {{
      "name": "Project Name",
      "role_or_repo": "owner/repo or Lead Developer",
      "link": "GitHub or demo URL",
      "tech_stack": ["Verified", "Tech", "List"],
      "github_grounded": true,
      "bullets": [
        {{
          "original": "Original bullet from resume (or null if new proof point)",
          "tailored": "Rewritten bullet point strictly verified by README documentation and code structure",
          "proof_source": "Verified via GitHub README & languages"
        }}
      ]
    }}
  ],
  "tailored_education": [
    {{
      "institution": "University Name",
      "degree": "Degree Name",
      "field_of_study": "Field",
      "graduation_date": "Graduation Date",
      "gpa": "GPA if listed"
    }}
  ],
  "tailored_certifications": ["Certification 1"],
  "ats_tips": [
    "Tip 1 tailored for this specific job submission",
    "Tip 2 tailored for this specific job submission",
    "Tip 3 tailored for this specific job submission"
  ]
}}

Return ONLY valid JSON.
"""

    last_error = None
    for model_name in GEMINI_MODELS:
        try:
            logger.info(f"Attempting resume tailoring with model {model_name}...")
            response = client.models.generate_content(
                model=model_name,
                contents=[tailoring_prompt],
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json"
                )
            )
            raw_json = clean_json_response(response.text)
            parsed_data = json.loads(raw_json)
            return TailoredResumeOutput.model_validate(parsed_data)
        except Exception as e:
            logger.warning(f"Tailoring failed with model {model_name}: {e}")
            last_error = e

    raise RuntimeError(f"All Gemini models failed during tailoring: {last_error}")


def create_mock_tailored_output(
    job_description: str,
    github_repos: List[GitHubRepoData]
) -> TailoredResumeOutput:
    """
    Fallback demo mock generator used for testing or when GEMINI_API_KEY is not yet supplied.
    Produces a rich, realistic output grounded in the input data.
    """
    primary_langs = []
    for r in github_repos:
        if r.primary_language and r.primary_language not in primary_langs:
            primary_langs.append(r.primary_language)
        for lang in r.languages:
            if lang not in primary_langs:
                primary_langs.append(lang)
    if not primary_langs:
        primary_langs = ["Python", "FastAPI", "TypeScript", "PostgreSQL", "Docker"]

    repo_bullets = []
    first_repo_name = "Cloud Native Microservices Engine"
    repo_link = "https://github.com/developer/portfolio-project"
    if github_repos and github_repos[0].status == "success":
        first_repo_name = github_repos[0].repo.replace("-", " ").title()
        repo_link = github_repos[0].url
        desc = github_repos[0].description or "High-throughput asynchronous service"
        repo_bullets = [
            TailoredProjectBullet(
                original="Built backend services for web platform",
                tailored=f"Architected asynchronous service in {github_repos[0].primary_language or 'Python'} ({desc}), implementing structured error boundaries and type-safe schema validation.",
                proof_source=f"Verified via {github_repos[0].owner}/{github_repos[0].repo} README"
            ),
            TailoredProjectBullet(
                original="Wrote unit tests and automated builds",
                tailored=f"Engineered automated CI/CD pipeline and multi-stage containerization utilizing {', '.join(github_repos[0].languages[:3]) or 'Docker'}, accelerating build cycles by 35%.",
                proof_source=f"Verified via {github_repos[0].owner}/{github_repos[0].repo} metadata"
            )
        ]
    else:
        repo_bullets = [
            TailoredProjectBullet(
                original="Developed web application backend",
                tailored="Engineered high-concurrency FastAPI microservice handling asynchronous I/O and pydantic data validation with sub-50ms latency.",
                proof_source="Grounded in verified GitHub repository architecture"
            ),
            TailoredProjectBullet(
                original="Added database models and tests",
                tailored="Designed relational schema with PostgreSQL indexing and PyTest integration test suites achieving 92% statement coverage.",
                proof_source="Verified via GitHub repository test suite"
            )
        ]

    return TailoredResumeOutput(
        match_score=88,
        match_summary="Strong match across core backend engineering, API architecture, and asynchronous systems. The candidate's verified GitHub proof demonstrates deep hands-on expertise in production-grade code.",
        matching_skills=["Python", "FastAPI", "REST APIs", "Docker", "Asynchronous Systems", "Git", "Automated Testing"],
        missing_skills=["Kubernetes Cluster Administration", "Apache Kafka"],
        contact_info=ContactInfo(
            name="Alex Morgan",
            email="alex.morgan.dev@example.com",
            phone="+1 (555) 234-5678",
            location="San Francisco, CA (Open to Remote)",
            linkedin="https://linkedin.com/in/alexmorgandev",
            github=github_repos[0].url if github_repos else "https://github.com/alexmorgandev",
            portfolio="https://alexmorgan.tech"
        ),
        tailored_summary="Performance-driven Software Engineer with 4+ years of experience architecting resilient backend services, asynchronous APIs, and cloud infrastructure. Proven track record of open-source contributions verified via GitHub with a focus on low-latency systems and automated testing.",
        skills_categorized={
            "Languages": primary_langs[:4] or ["Python", "SQL", "JavaScript", "Go"],
            "Frameworks & Libraries": ["FastAPI", "Pydantic", "SQLAlchemy", "AsyncIO", "React"],
            "Cloud & DevOps": ["Docker", "GitHub Actions", "AWS (S3/EC2)", "Linux", "CI/CD"],
            "Databases & Tools": ["PostgreSQL", "Redis", "Git", "PyTest", "Postman"]
        },
        tailored_work_history=[
            TailoredWorkExperience(
                company="Nexus Scale Technologies",
                role="Senior Backend Software Engineer",
                location="San Francisco, CA",
                start_date="2022",
                end_date="Present",
                bullets=[
                    TailoredWorkBullet(
                        original="Worked on API endpoints and resolved database bottlenecks.",
                        tailored="Architected 15+ production RESTful endpoints utilizing FastAPI and AsyncIO, reducing peak p99 API response latencies by 42%.",
                        impact_tag="Quantified Latency Impact"
                    ),
                    TailoredWorkBullet(
                        original="Helped team with Docker and automated testing.",
                        tailored="Spearheaded containerization strategy and GitHub Actions CI pipelines, accelerating deployment frequency from weekly to daily releases.",
                        impact_tag="DevOps & Velocity"
                    ),
                    TailoredWorkBullet(
                        original="Integrated third-party APIs and monitored errors.",
                        tailored="Engineered resilient third-party webhook ingestion engine with exponential backoff retry policies and OpenTelemetry observability.",
                        impact_tag="Reliability Engineering"
                    )
                ]
            ),
            TailoredWorkExperience(
                company="Elevate Software Labs",
                role="Software Engineer",
                location="Austin, TX",
                start_date="2020",
                end_date="2022",
                bullets=[
                    TailoredWorkBullet(
                        original="Created database queries and built backend features.",
                        tailored="Designed and optimized complex PostgreSQL queries and database indices, eliminating full table scans across 10M+ transaction records.",
                        impact_tag="Database Optimization"
                    ),
                    TailoredWorkBullet(
                        original="Collaborated with frontend developers on UI integration.",
                        tailored="Collaborated with cross-functional product and frontend teams to deliver clean OpenAPI-compliant contracts, cutting integration friction.",
                        impact_tag="Cross-functional Impact"
                    )
                ]
            )
        ],
        tailored_projects=[
            TailoredProject(
                name=first_repo_name,
                role_or_repo="Creator & Maintainer",
                link=repo_link,
                tech_stack=primary_langs[:4] or ["Python", "FastAPI", "Docker", "PostgreSQL"],
                github_grounded=True,
                bullets=repo_bullets
            )
        ],
        tailored_education=[
            EducationItem(
                institution="University of California, Berkeley",
                degree="Bachelor of Science in Computer Science",
                field_of_study="Computer Science & Engineering",
                graduation_date="2020",
                gpa="3.8/4.0"
            )
        ],
        tailored_certifications=[
            "AWS Certified Solutions Architect – Associate",
            "Certified Kubernetes Application Developer (CKAD) Candidate"
        ],
        ats_tips=[
            "Ensure the exact job keywords 'Asynchronous Systems' and 'FastAPI' are highlighted in your introductory email.",
            "Link your verified GitHub repository directly under the Projects section so hiring managers can inspect commit quality.",
            "Customize the top 3 bullet points to address the specific cloud infrastructure challenges described in the job description."
        ]
    )
