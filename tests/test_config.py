"""Tests for secret resolution and startup validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from notes_mcp.config import ConfigError, Settings, _secret_env
from notes_mcp.git_ops import GitOps


def test_secret_env_direct(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "  tok-123  ")
    assert _secret_env("GITHUB_TOKEN") == "tok-123"


def test_secret_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret = tmp_path / "s"
    secret.write_text("tok-from-file\n")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN_FILE", str(secret))
    assert _secret_env("GITHUB_TOKEN") == "tok-from-file"


def test_secret_env_direct_wins_over_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret = tmp_path / "s"
    secret.write_text("file-token")
    monkeypatch.setenv("GITHUB_TOKEN", "env-token")
    monkeypatch.setenv("GITHUB_TOKEN_FILE", str(secret))
    assert _secret_env("GITHUB_TOKEN") == "env-token"


def test_secret_env_missing_or_bad_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN_FILE", raising=False)
    assert _secret_env("GITHUB_TOKEN") is None
    monkeypatch.setenv("GITHUB_TOKEN_FILE", str(tmp_path / "nope"))
    with pytest.raises(ConfigError, match="missing"):
        _secret_env("GITHUB_TOKEN")
    empty = tmp_path / "empty"
    empty.write_text("  \n")
    monkeypatch.setenv("GITHUB_TOKEN_FILE", str(empty))
    with pytest.raises(ConfigError, match="empty"):
        _secret_env("GITHUB_TOKEN")


AUTH_VARS = (
    "PUBLIC_URL",
    "OWNER_GITHUB_LOGIN",
    "WRITE_PATHS",
    "PROPOSE_PATHS",
    "NEVER_PATHS",
    "GITHUB_OAUTH_CLIENT_ID",
    "GITHUB_OAUTH_CLIENT_SECRET",
    "GITHUB_OAUTH_CLIENT_SECRET_FILE",
)


def _clear(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (*AUTH_VARS, "GITHUB_TOKEN", "GITHUB_TOKEN_FILE"):
        monkeypatch.delenv(var, raising=False)


def _complete(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PUBLIC_URL", "https://atlas.example.com/")
    monkeypatch.setenv("OWNER_GITHUB_LOGIN", "Alice")
    monkeypatch.setenv("GITHUB_OAUTH_CLIENT_ID", "cid")
    monkeypatch.setenv("GITHUB_OAUTH_CLIENT_SECRET", "shh")


def test_auth_is_mandatory(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    with pytest.raises(ConfigError, match="PUBLIC_URL"):
        Settings.from_env()
    _complete(monkeypatch)
    monkeypatch.delenv("OWNER_GITHUB_LOGIN")
    with pytest.raises(ConfigError, match="OWNER_GITHUB_LOGIN"):
        Settings.from_env()


def test_complete_config(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    _complete(monkeypatch)
    settings = Settings.from_env()
    assert settings.owner_login == "alice"
    assert settings.resource_url == "https://atlas.example.com/mcp"
    assert settings.write_paths == ("notes",)
    assert settings.github_oauth_client_secret == "shh"


def test_exactly_one_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    _complete(monkeypatch)
    monkeypatch.setenv("OWNER_GITHUB_LOGIN", "alice,bob")
    with pytest.raises(ConfigError, match="exactly one"):
        Settings.from_env()


@pytest.mark.parametrize("value", ["**", "", " , ", "../etc", "notes/../x", "*"])
def test_write_paths_must_be_folders(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    _clear(monkeypatch)
    _complete(monkeypatch)
    monkeypatch.setenv("WRITE_PATHS", value)
    with pytest.raises(ConfigError, match="WRITE_PATHS"):
        Settings.from_env()


def test_tier_paths_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    _complete(monkeypatch)
    monkeypatch.setenv("WRITE_PATHS", "notes, tasks ,domains/*")
    monkeypatch.setenv("PROPOSE_PATHS", "CLAUDE.md,domains/*/context.md,")
    monkeypatch.setenv("NEVER_PATHS", "domains/*/commands")
    settings = Settings.from_env()
    assert settings.write_paths == ("notes", "tasks", "domains/*")
    assert settings.propose_paths == ("CLAUDE.md", "domains/*/context.md")
    assert settings.never_paths == ("domains/*/commands",)


@pytest.mark.parametrize("name", ["PROPOSE_PATHS", "NEVER_PATHS"])
def test_tier_paths_refuse_whole_repo(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    _clear(monkeypatch)
    _complete(monkeypatch)
    monkeypatch.setenv(name, "**")
    with pytest.raises(ConfigError, match=name):
        Settings.from_env()


def test_git_env_carries_askpass_and_password(tmp_path: Path) -> None:
    ops = GitOps(repo_path=tmp_path, token="tok-xyz")
    env = ops._git_env()
    assert env["GIT_PASSWORD"] == "tok-xyz"
    askpass = Path(env["GIT_ASKPASS"])
    assert askpass.is_file()
    text = askpass.read_text()
    assert "printenv GIT_PASSWORD" in text
    assert "tok-xyz" not in text  # secret never written to disk


def test_git_env_without_token(tmp_path: Path) -> None:
    env = GitOps(repo_path=tmp_path)._git_env()
    assert "GIT_PASSWORD" not in env
    assert "GIT_ASKPASS" not in env


def test_read_pull_seconds_defaults_and_rejects_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    _complete(monkeypatch)
    monkeypatch.delenv("READ_PULL_SECONDS", raising=False)
    assert Settings.from_env().read_pull_seconds == 300
    monkeypatch.setenv("READ_PULL_SECONDS", "-1")
    with pytest.raises(ConfigError, match="READ_PULL_SECONDS"):
        Settings.from_env()
