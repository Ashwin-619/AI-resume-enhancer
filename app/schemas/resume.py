from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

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
