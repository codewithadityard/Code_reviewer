import json
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

import httpx


def parse_pr_url(pr_url: str) -> Tuple[str, str, int]:
    """
    Parses a GitHub Pull Request URL into (owner, repo, pr_number).
    Example: https://github.com/octocat/hello-world/pull/42 -> ('octocat', 'hello-world', 42)
    """
    match = re.match(
        r"https?://github\.com/([^/]+)/([^/]+)/pull/(\d+)",
        pr_url.strip(),
    )
    if not match:
        raise ValueError(
            "Invalid GitHub PR URL. Expected format: https://github.com/<owner>/<repo>/pull/<number>"
        )
    return match.group(1), match.group(2), int(match.group(3))


class GitHubMCPClient:
    """
    GitHub integration client supporting:
      1. Model Context Protocol (MCP) stdio transport to the official GitHub MCP Server
         (`@modelcontextprotocol/server-github` via npx or Docker) when enabled & available.
      2. Automatic fallback to GitHub REST API v3 via httpx so PR fetching and review
         posting work reliably even without Node/npx installed.
    """

    def __init__(self, token: Optional[str] = None):
        self.token = (
            token
            or os.environ.get("GITHUB_PERSONAL_ACCESS_TOKEN")
            or os.environ.get("GITHUB_TOKEN")
            or ""
        ).strip()
        self.use_mcp = os.environ.get("GITHUB_MCP_ENABLED", "true").lower() in ("true", "1", "yes")
        self.api_base = "https://api.github.com"

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "AutoDev-Code-Reviewer",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    async def _call_mcp_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[Any]:
        """
        Attempts to invoke a tool on the official GitHub MCP Server over stdio.
        Returns parsed JSON/text on success, or None if MCP SDK / server is unavailable.
        """
        if not self.use_mcp or not self.token:
            return None

        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:
            return None

        npx_bin = shutil.which("npx")
        if not npx_bin:
            return None

        server_params = StdioServerParameters(
            command=npx_bin,
            args=["-y", "@modelcontextprotocol/server-github"],
            env={**os.environ, "GITHUB_PERSONAL_ACCESS_TOKEN": self.token},
        )

        try:
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments=arguments)
                    if not result or not result.content:
                        return None
                    text_parts = [
                        getattr(c, "text", str(c))
                        for c in result.content
                    ]
                    combined = "\n".join(text_parts).strip()
                    try:
                        return json.loads(combined)
                    except Exception:
                        return combined
        except Exception as exc:
            print(f" [GITHUB MCP] Falling back to REST API ({type(exc).__name__}: {exc})")
            return None

    async def fetch_pr_context(
        self,
        owner: str,
        repo: str,
        pr_number: int,
        max_files: int = 10,
    ) -> Dict[str, Any]:
        """
        Fetches PR metadata, changed files (with diffs), and raw source contents
        for Python files via GitHub MCP (with REST API fallback).
        """
        transport = "rest"
        pr_meta = await self._call_mcp_tool(
            "get_pull_request",
            {"owner": owner, "repo": repo, "pull_number": pr_number},
        )
        pr_files_raw = await self._call_mcp_tool(
            "get_pull_request_files",
            {"owner": owner, "repo": repo, "pull_number": pr_number},
        )

        async with httpx.AsyncClient(headers=self._headers(), timeout=20.0) as client:
            if isinstance(pr_meta, dict) and pr_meta.get("title"):
                transport = "mcp"
            else:
                resp = await client.get(f"{self.api_base}/repos/{owner}/{repo}/pulls/{pr_number}")
                resp.raise_for_status()
                pr_meta = resp.json()

            if not isinstance(pr_files_raw, list):
                resp = await client.get(
                    f"{self.api_base}/repos/{owner}/{repo}/pulls/{pr_number}/files",
                    params={"per_page": max_files},
                )
                resp.raise_for_status()
                pr_files_raw = resp.json()

            head_sha = (pr_meta.get("head") or {}).get("sha", "")
            files_out: List[Dict[str, Any]] = []

            for f in pr_files_raw[:max_files]:
                filename = f.get("filename", "")
                patch = f.get("patch", "")
                raw_url = f.get("raw_url", "")
                status = f.get("status", "modified")
                source_code = ""

                if filename.endswith(".py") and status != "removed":
                    if raw_url:
                        try:
                            raw_resp = await client.get(raw_url)
                            if raw_resp.status_code == 200:
                                source_code = raw_resp.text
                        except Exception:
                            source_code = ""

                files_out.append({
                    "path": filename,
                    "status": status,
                    "diff": patch,
                    "source_code": source_code,
                    "additions": f.get("additions", 0),
                    "deletions": f.get("deletions", 0),
                })

        return {
            "transport": transport,
            "repo_url": f"https://github.com/{owner}/{repo}",
            "owner": owner,
            "repo": repo,
            "pr_id": pr_number,
            "commit_sha": head_sha,
            "title": pr_meta.get("title", f"PR #{pr_number}"),
            "body": pr_meta.get("body") or "",
            "files": files_out,
        }

    async def post_pr_review(
        self,
        owner: str,
        repo: str,
        pr_number: int,
        body: str,
        event: str = "COMMENT",
    ) -> Dict[str, Any]:
        """
        Posts an approved review comment to a GitHub Pull Request via MCP or REST fallback.
        """
        if not self.token:
            return {
                "posted": False,
                "reason": "GITHUB_PERSONAL_ACCESS_TOKEN / GITHUB_TOKEN not configured.",
            }

        mcp_res = await self._call_mcp_tool(
            "create_pull_request_review",
            {
                "owner": owner,
                "repo": repo,
                "pull_number": pr_number,
                "body": body,
                "event": event,
            },
        )
        if mcp_res is not None:
            return {"posted": True, "transport": "mcp", "response": mcp_res}

        async with httpx.AsyncClient(headers=self._headers(), timeout=20.0) as client:
            resp = await client.post(
                f"{self.api_base}/repos/{owner}/{repo}/pulls/{pr_number}/reviews",
                json={"body": body, "event": event},
            )
            resp.raise_for_status()
            return {"posted": True, "transport": "rest", "response": resp.json()}


github_mcp_client = GitHubMCPClient()
