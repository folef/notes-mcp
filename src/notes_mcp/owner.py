"""The one person allowed in: a GitHub account pinned by its numeric id.

OWNER_GITHUB_LOGIN names the account. Its numeric id is pinned at first
sign-in, so a later holder of the username gets nothing, while the owner
keeps access after renaming. Tokens carry the owner's generation;
`revoke_all` bumps it, which ends every session at once (used on
refresh-token reuse).

The owner reads the whole repo; what it may write, propose or never touch
is the Grants it is given (WRITE_PATHS, PROPOSE_PATHS, NEVER_PATHS).
State persists as JSON in the OAuth state dir.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from notes_mcp.access import Grants


@dataclass(frozen=True)
class GitHubUser:
    id: int
    login: str


@dataclass(frozen=True)
class Principal:
    """The resolved caller of a tool: identity for commits plus access."""

    subject: str
    name: str
    email: str
    grants: Grants


class Owner:
    def __init__(self, path: Path, login: str, grants: Grants) -> None:
        self.path = path
        self.login = login.strip().lower()
        self.grants = grants
        self._lock = threading.Lock()
        self._github_id: int | None = None
        self._generation = 0
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        raw = json.loads(self.path.read_text())
        self._generation = int(raw.get("generation", 0))
        if raw.get("login") == self.login:
            self._github_id = raw.get("github_id")
        else:  # owner changed in config: unpin and end the old owner's sessions
            self._generation += 1

    def _save(self) -> None:
        data = {"login": self.login, "github_id": self._github_id, "generation": self._generation}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)

    def _subject(self) -> str:
        return f"owner:{self._github_id}"

    def login_github(self, user: GitHubUser) -> str | None:
        """Subject for the owner's GitHub account, or None for anyone else."""
        with self._lock:
            if self._github_id is None and user.login.lower() == self.login:
                self._github_id = user.id
                self._save()
            return self._subject() if user.id == self._github_id else None

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def resolve(self, subject: str, generation: int) -> Principal | None:
        """The owner, if this token subject and generation are still current."""
        with self._lock:
            if self._github_id is None or subject != self._subject():
                return None
            if generation != self._generation:
                return None
            return Principal(
                subject=subject,
                name=self.login,
                email=f"{self._github_id}+{self.login}@users.noreply.github.com",
                grants=self.grants,
            )

    def revoke_all(self) -> None:
        with self._lock:
            self._generation += 1
            self._save()
