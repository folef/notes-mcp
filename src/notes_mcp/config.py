"""Environment-driven configuration.

Secrets accept two forms, 12-factor style: `NAME` holds the value directly,
or `NAME_FILE` points at a file containing it (the direct form wins if both
are set). Plain env vars suit single-admin deploys; the _FILE form suits
Docker-secret setups.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# A read pulls from the remote first when the last pull is older than this.
DEFAULT_READ_PULL_SECONDS = 300


class ConfigError(Exception):
    """Raised at startup when required configuration is missing or invalid."""


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _secret_env(name: str) -> str | None:
    """Resolve a secret from $NAME or $NAME_FILE (direct value wins)."""
    direct = os.environ.get(name)
    if direct and direct.strip():
        return direct.strip()
    file_raw = os.environ.get(f"{name}_FILE")
    if not file_raw:
        return None
    path = Path(file_raw)
    if not path.is_file():
        raise ConfigError(f"{name}_FILE {path} is missing")
    value = path.read_text().strip()
    if not value:
        raise ConfigError(f"{name}_FILE {path} is empty")
    return value


def _paths_env(name: str, default: str, *, required: bool = False) -> tuple[str, ...]:
    """Comma-separated repo path patterns (see access.py). Never the whole repo."""
    raw = os.environ.get(name, default)
    paths = tuple(p.strip().strip("/") for p in raw.split(",") if p.strip())
    if required and not paths:
        raise ConfigError(f"{name} must list at least one repo folder, e.g. notes")
    if any(p in ("*", "**") or ".." in p.split("/") for p in paths):
        raise ConfigError(f"{name} must list repo folders or files, e.g. notes or notes,journal")
    return paths


@dataclass(frozen=True)
class Settings:
    notes_repo_path: Path
    notes_repo_url: str | None
    notes_repo_branch: str
    github_token: str | None
    git_author_name: str
    git_author_email: str
    host: str
    port: int
    log_level: str
    public_url: str
    owner_login: str
    write_paths: tuple[str, ...]
    propose_paths: tuple[str, ...]
    never_paths: tuple[str, ...]
    instructions_path: str | None
    read_pull_seconds: int
    github_oauth_client_id: str
    github_oauth_client_secret: str
    oauth_state_dir: Path

    @property
    def resource_url(self) -> str:
        """The MCP endpoint: tokens are bound to it (RFC 8707 audience)."""
        return f"{self.public_url}/mcp"

    @classmethod
    def from_env(cls) -> Settings:
        repo_path = Path(os.environ.get("NOTES_REPO_PATH", "/repo"))
        host = os.environ.get("MCP_HOST", "127.0.0.1")
        log_level = os.environ.get("LOG_LEVEL", "info").lower()

        port = _int_env("MCP_PORT", 8000)

        if log_level not in {"debug", "info", "warning", "error"}:
            raise ConfigError(
                f"LOG_LEVEL must be one of debug/info/warning/error, got {log_level!r}"
            )

        # Auth is mandatory: there is no unauthenticated mode to fall into.
        public_url = (os.environ.get("PUBLIC_URL") or "").rstrip("/")
        owner_login = (os.environ.get("OWNER_GITHUB_LOGIN") or "").strip().lower()
        gh_client_id = os.environ.get("GITHUB_OAUTH_CLIENT_ID") or ""
        gh_oauth_secret = _secret_env("GITHUB_OAUTH_CLIENT_SECRET") or ""
        required = {
            "PUBLIC_URL": public_url,
            "OWNER_GITHUB_LOGIN": owner_login,
            "GITHUB_OAUTH_CLIENT_ID": gh_client_id,
            "GITHUB_OAUTH_CLIENT_SECRET(_FILE)": gh_oauth_secret,
        }
        if missing := [name for name, value in required.items() if not value]:
            raise ConfigError(f"missing required configuration: {' / '.join(missing)}")
        if "," in owner_login:
            raise ConfigError("OWNER_GITHUB_LOGIN takes exactly one GitHub login")
        write_paths = _paths_env("WRITE_PATHS", "notes", required=True)
        propose_paths = _paths_env("PROPOSE_PATHS", "")
        never_paths = _paths_env("NEVER_PATHS", "")
        read_pull_seconds = _int_env("READ_PULL_SECONDS", DEFAULT_READ_PULL_SECONDS)
        if read_pull_seconds < 0:
            raise ConfigError("READ_PULL_SECONDS must be 0 or more")

        return cls(
            notes_repo_path=repo_path,
            notes_repo_url=os.environ.get("NOTES_REPO_URL") or None,
            notes_repo_branch=os.environ.get("NOTES_REPO_BRANCH", "main"),
            github_token=_secret_env("GITHUB_TOKEN"),
            git_author_name=os.environ.get("GIT_AUTHOR_NAME", "Claude MCP"),
            git_author_email=os.environ.get(
                "GIT_AUTHOR_EMAIL", "claude-mcp@users.noreply.github.com"
            ),
            host=host,
            port=port,
            log_level=log_level,
            public_url=public_url,
            owner_login=owner_login,
            write_paths=write_paths,
            propose_paths=propose_paths,
            never_paths=never_paths,
            instructions_path=(os.environ.get("INSTRUCTIONS_PATH") or "").strip() or None,
            read_pull_seconds=read_pull_seconds,
            github_oauth_client_id=gh_client_id,
            github_oauth_client_secret=gh_oauth_secret,
            oauth_state_dir=Path(os.environ.get("OAUTH_STATE_DIR", "/data")),
        )

    def validate_startup(self) -> None:
        """Refuse to start on unusable configuration."""
        has_tree = self.notes_repo_path.is_dir()
        if not has_tree and not self.notes_repo_url:
            raise ConfigError(
                f"NOTES_REPO_PATH {self.notes_repo_path} does not exist and "
                "NOTES_REPO_URL is not set — nothing to serve and nothing to clone."
            )
        if (
            self.notes_repo_url
            and not (self.notes_repo_path / ".git").exists()
            and has_tree
            and any(self.notes_repo_path.iterdir())
        ):
            raise ConfigError(
                f"NOTES_REPO_PATH {self.notes_repo_path} is non-empty but not a "
                "git repo; refusing to clone over it."
            )
