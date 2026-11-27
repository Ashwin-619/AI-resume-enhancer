"""
GitHub Service for AI Resume Tailor & GitHub Proof Engine
Fetches repository metadata, languages, and raw README markdown from GitHub's REST API.
Extracts grounded engineering facts (architecture, tech stack, features) to eliminate hallucinations.
"""

import os
import re
import base64
import logging
from typing import Dict, Any, List, Optional
import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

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


def parse_github_url(url: str) -> Optional[tuple[str, str]]:
    """
    Extracts (owner, repo) from standard GitHub URLs:
    - https://github.com/owner/repo
    - http://github.com/owner/repo
    - github.com/owner/repo
    - https://github.com/owner/repo.git
    - https://github.com/owner/repo/tree/main
    """
    if not url:
        return None
    url = url.strip()
    # Normalize scheme
    if not url.startswith("http://") and not url.startswith("https://"):
        url = "https://" + url

    pattern = r"github\.com[/:](?P<owner>[^/\s]+)/(?P<repo>[^/#?\s]+)"
    match = re.search(pattern, url, re.IGNORECASE)
    if not match:
        return None

    owner = match.group("owner")
    repo = match.group("repo")
    # Clean trailing .git or slashes
    if repo.endswith(".git"):
        repo = repo[:-4]
    repo = repo.strip("/")
    return owner, repo


def clean_readme_content(content: str, max_chars: int = 8000) -> str:
    """
    Cleans raw README markdown to keep the highest signal-to-noise ratio:
    - Removes base64 data URIs
    - Removes excessive badge shields
    - Removes large HTML comments
    - Truncates to max_chars to keep prompt token-efficient
    """
    if not content:
        return ""

    # Remove data:image base64 embedded strings
    cleaned = re.sub(r'data:image/[^;]+;base64,[a-zA-Z0-9+/=]+', '[Embedded Image]', content)
    
    # Remove HTML comments <!-- ... -->
    cleaned = re.sub(r'<!--[\s\S]*?-->', '', cleaned)
    
    # Remove repeated badges like [![...](https://img.shields.io/...)]
    cleaned = re.sub(r'\[!\[.*?\]\(https?://(?:img\.shields\.io|badge\.fury\.io)[^\)]*\)\]\([^\)]*\)', '', cleaned)
    
    # Condense consecutive blank lines
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()

    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + f"\n\n[... README truncated for brevity ({len(content)} total characters) ...]"

    return cleaned


async def fetch_github_repo(url: str, github_token: Optional[str] = None) -> GitHubRepoData:
    """
    Asynchronously queries GitHub REST API to fetch metadata and raw README.
    """
    parsed = parse_github_url(url)
    if not parsed:
        return GitHubRepoData(
            url=url,
            owner="",
            repo="",
            status="error",
            error_message="Invalid GitHub URL format. Expected: https://github.com/owner/repo"
        )

    owner, repo = parsed
    token = github_token or os.getenv("GITHUB_TOKEN")

    headers = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "AI-Resume-Tailor-Engine/1.0"
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    api_base = f"https://api.github.com/repos/{owner}/{repo}"

    async with httpx.AsyncClient(timeout=12.0) as client:
        try:
            # 1. Fetch main repo metadata
            repo_resp = await client.get(api_base, headers=headers)
            if repo_resp.status_code == 404:
                return GitHubRepoData(
                    url=url, owner=owner, repo=repo, status="error",
                    error_message=f"Repository '{owner}/{repo}' not found or is private."
                )
            elif repo_resp.status_code == 403:
                return GitHubRepoData(
                    url=url, owner=owner, repo=repo, status="error",
                    error_message="GitHub API rate limit exceeded. Set GITHUB_TOKEN in .env or try again later."
                )
            elif repo_resp.status_code != 200:
                return GitHubRepoData(
                    url=url, owner=owner, repo=repo, status="error",
                    error_message=f"GitHub API returned HTTP {repo_resp.status_code}"
                )

            repo_json = repo_resp.json()
            description = repo_json.get("description") or ""
            primary_language = repo_json.get("language") or ""
            topics = repo_json.get("topics", [])
            stars = repo_json.get("stargazers_count", 0)
            default_branch = repo_json.get("default_branch", "main")

            # 2. Fetch languages breakdown
            languages: List[str] = []
            try:
                lang_resp = await client.get(f"{api_base}/languages", headers=headers)
                if lang_resp.status_code == 200:
                    lang_dict = lang_resp.json()
                    languages = list(lang_dict.keys())
            except Exception as e:
                logger.warning(f"Failed to fetch languages for {owner}/{repo}: {e}")

            # 3. Fetch README content
            readme_text = ""
            readme_headers = headers.copy()
            readme_headers["Accept"] = "application/vnd.github.raw+json"
            
            try:
                readme_resp = await client.get(f"{api_base}/readme", headers=readme_headers)
                if readme_resp.status_code == 200:
                    readme_text = readme_resp.text
                elif readme_resp.status_code == 404:
                    # Fallback directly to raw.githubusercontent.com for default branch
                    raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{default_branch}/README.md"
                    raw_resp = await client.get(raw_url, headers={"User-Agent": headers["User-Agent"]})
                    if raw_resp.status_code == 200:
                        readme_text = raw_resp.text
                    else:
                        readme_text = f"Project {owner}/{repo}: {description}. Technologies: {', '.join(languages or [primary_language])}"
            except Exception as e:
                logger.warning(f"Failed to fetch README for {owner}/{repo}: {e}")
                readme_text = f"Project {owner}/{repo}: {description}. Technologies: {', '.join(languages or [primary_language])}"

            cleaned_readme = clean_readme_content(readme_text)

            return GitHubRepoData(
                url=url,
                owner=owner,
                repo=repo,
                title=f"{owner}/{repo}",
                description=description,
                primary_language=primary_language,
                languages=languages,
                topics=topics,
                stars=stars,
                readme_content=cleaned_readme,
                status="success"
            )

        except httpx.RequestError as exc:
            logger.error(f"Network error querying GitHub API for {url}: {exc}")
            return GitHubRepoData(
                url=url,
                owner=owner,
                repo=repo,
                status="error",
                error_message=f"Network error connecting to GitHub: {str(exc)}"
            )


async def fetch_all_github_repos(urls: List[str], github_token: Optional[str] = None) -> List[GitHubRepoData]:
    """
    Concurrently fetches multiple GitHub repos.
    """
    tasks = [fetch_github_repo(u.strip(), github_token) for u in urls if u.strip()]
    import asyncio
    results = await asyncio.gather(*tasks, return_exceptions=False)
    return results
