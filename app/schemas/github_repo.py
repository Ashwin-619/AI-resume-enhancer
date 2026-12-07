from typing import List, Optional
from pydantic import BaseModel, Field


class GitHubRepoData(BaseModel):
    url: str
    owner: str
    repo: str
    title: str = ""
    description: Optional[str] = ""
    primary_language: Optional[str] = ""
    languages: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    stars: int = 0
    readme_content: str = ""
    status: str = "success"  # "success" or "error"
    error_message: Optional[str] = None
