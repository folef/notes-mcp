"""Tests for read_note_file and note history."""

from __future__ import annotations

import base64
from pathlib import Path

from conftest import git, make_note

from notes_mcp.files import read_note_file
from notes_mcp.git_ops import GitOps
from notes_mcp.notes import NotesStore

# ----------------------------------------------------------------------


def test_read_note_file_text_and_binary(store: NotesStore) -> None:
    result = read_note_file(store, "cycling-analysis", "scripts/analyze.py")
    assert result["encoding"] == "utf-8"
    assert "Analyze a FIT file" in result["content"]
    result = read_note_file(store, "cycling-analysis", "ride.fit")
    assert result["encoding"] == "base64"
    assert base64.b64decode(result["content_b64"]).startswith(b"\x00\x01")


def test_read_note_file_rejects_escapes(store: NotesStore, repo: Path) -> None:
    for bad in ["../bikepacking-gear/index.md", "/etc/passwd", ".git/config", "a/../../x"]:
        assert read_note_file(store, "cycling-analysis", bad)["error"] == "invalid_filename", bad
    assert read_note_file(store, "cycling-analysis", "ghost.csv")["error"] == "file_not_found"
    make_note(repo, "plain", body="x\n")
    # file notes: id ends in .md
    (repo / "solo.md").write_text("x\n")
    assert read_note_file(store, "solo.md", "a.csv")["error"] == "not_a_folder_note"


# ----------------------------------------------------------------------
# note history + restore (git-backed)


def test_history_lists_commits_newest_first(git_repo: Path) -> None:
    ops = GitOps(repo_path=git_repo)
    index = git_repo / "bikepacking-gear" / "index.md"
    for label in ("second", "third"):
        index.write_text(index.read_text() + f"\n{label}\n")
        git(git_repo, "commit", "-am", f"{label} version")
    history = ops.file_history("bikepacking-gear", 10)
    assert [h["message"] for h in history][:2] == ["third version", "second version"]
    assert history[-1]["message"] == "initial"


def test_history_non_git_is_empty(store: NotesStore) -> None:
    ops = GitOps(repo_path=store.repo_path)
    assert ops.file_history("bikepacking-gear") == []
