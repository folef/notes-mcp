"""Pull requests for proposed changes (paths in PROPOSE_PATHS).

The server opens a pull request from an `atlas/proposals/...` branch into
the tracked branch and stops there: it has no code that merges, approves
or comments. A person reviews and merges on GitHub.
"""

from __future__ import annotations

import datetime as dt
import re
import secrets
from dataclasses import dataclass
from typing import Any

import httpx

from notes_mcp.git_ops import PROPOSAL_PREFIX, GitError

API = "https://api.github.com"
_REPO_URL = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")
PR_BODY = (
    "Proposed through the Atlas MCP connector (a Claude session) for {owner}.\n\n"
    "Path `{path}` is review-only: the server never merges this. "
    "Read the diff before merging; close the PR to discard it."
)


def branch_name(note_id: str, now: dt.datetime | None = None) -> str:
    """atlas/proposals/<utc timestamp>-<slug of the path>-<random>."""
    stamp = (now or dt.datetime.now(dt.UTC)).strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", note_id.lower()).strip("-")[:40] or "change"
    return f"{PROPOSAL_PREFIX}{stamp}-{slug}-{secrets.token_hex(2)}"


@dataclass(frozen=True)
class PullRequests:
    repo_url: str | None
    token: str | None
    base: str

    def _repo(self) -> str:
        match = _REPO_URL.match(self.repo_url or "")
        if not match or not self.token:
            raise GitError(
                {"error": "proposals_unavailable", "details": {"reason": "no GitHub repo"}}
            )
        return f"{match.group(1)}/{match.group(2)}"

    def open(self, branch: str, title: str, *, path: str, owner: str) -> dict[str, Any]:
        """Open the PR; on failure the branch stays pushed and is reported."""
        response = httpx.post(
            f"{API}/repos/{self._repo()}/pulls",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            json={
                "title": title,
                "head": branch,
                "base": self.base,
                "body": PR_BODY.format(owner=owner, path=path),
            },
            timeout=20,
        )
        if response.status_code != 201:
            raise GitError(
                {
                    "error": "pull_request_failed",
                    "details": {"status": response.status_code, "branch": branch},
                }
            )
        data = response.json()
        return {"pr_url": data["html_url"], "pr_number": data["number"]}
