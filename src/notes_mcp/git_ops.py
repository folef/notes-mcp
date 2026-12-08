"""Git pull/commit/push wrapper for write tools.

Pattern: every write does pull --rebase → mutate → add → commit →
push, serialized by a single process-wide asyncio lock held by the caller
(server.py). Pull conflicts abort the operation with a structured error and
leave the tree clean; a rejected push is retried once after re-pulling.

Reads pull too, but only when the last pull is older than a set age
(`refresh_flow`), so what was pushed from elsewhere shows up without a write.

Two degraded modes make local dev painless and are safe in production:
- not a git repo at all → all git steps are no-ops (Phase 1 behavior);
- git repo without an "origin" remote → commit locally, skip pull/push.
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from notes_mcp.notes import NotesStore

logger = logging.getLogger("notes_mcp.git")

# Proposals are pushed only under this prefix; the tracked branch is never touched.
PROPOSAL_PREFIX = "atlas/proposals/"

# GIT_ASKPASS script: git calls it with "Username for ..." / "Password for ..."
# prompts. Username is a fixed placeholder (GitHub PATs ignore it); password
# comes from GIT_PASSWORD, set only on the git subprocess's environment.
# Credentials never touch .git/config or the remote URL.
_ASKPASS_SCRIPT = """\
#!/bin/sh
case "$1" in
  Username*) echo "x-access-token" ;;
  *) printenv GIT_PASSWORD ;;
esac
"""


@dataclass(frozen=True)
class Change:
    """One write: how to make it, which files it touches, its commit message and author."""

    mutate: Callable[[], dict[str, Any]]
    commit_paths: Callable[[dict[str, Any]], list[str]]
    message: Callable[[dict[str, Any]], str]
    author: tuple[str, str] | None = None


class GitError(Exception):
    """A git step failed; carries the structured error dict for the tool reply."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(payload["error"])
        self.payload = payload


@dataclass
class GitOps:
    repo_path: Path
    branch: str = "main"
    author_name: str = "Claude MCP"
    author_email: str = "claude-mcp@users.noreply.github.com"
    token: str | None = None
    _askpass: Path | None = field(default=None, init=False, repr=False)
    _pulled_at: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.repo_path = self.repo_path.resolve()
        self._probe()

    def _probe(self) -> None:
        self.enabled = (self.repo_path / ".git").exists()
        self.has_remote = self.enabled and self._run("remote", "get-url", "origin").returncode == 0
        if self.enabled:
            detected = self._detect_branch()
            if detected:
                self.branch = detected

    def _detect_branch(self) -> str | None:
        result = self._run("rev-parse", "--abbrev-ref", "HEAD")
        name = result.stdout.strip()
        return name if result.returncode == 0 and name != "HEAD" else None

    def _git_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        if self.token is not None:
            if self._askpass is None:
                fd, path = tempfile.mkstemp(prefix="askpass-", suffix=".sh")
                with os.fdopen(fd, "w") as fh:
                    fh.write(_ASKPASS_SCRIPT)
                os.chmod(path, stat.S_IRWXU)
                self._askpass = Path(path)
            env["GIT_ASKPASS"] = str(self._askpass)
            env["GIT_PASSWORD"] = self.token
        return env

    def _run(
        self, *args: str, timeout: int = 60, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "git",
                "-C",
                str(self.repo_path),
                "-c",
                f"user.name={self.author_name}",
                "-c",
                f"user.email={self.author_email}",
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**self._git_env(), **(env or {})},
        )

    def head_valid(self) -> bool:
        """True if HEAD points at a real commit.

        A clone killed mid-checkout (e.g. `docker rm -f` during startup)
        leaves `.git` with an unborn branch: reads work off the checked-out
        files, but every pull/commit fails. Startup uses this to detect the
        state and re-clone.
        """
        if not self.enabled:
            return False
        return self._run("rev-parse", "--verify", "HEAD").returncode == 0

    def clone(self, url: str) -> None:
        """Clone `url` into repo_path (used at container startup).

        Any existing contents (e.g. the debris of an interrupted clone) are
        removed first — a failed `git clone` into a pre-existing directory
        does not clean up after itself.
        """
        self.repo_path.mkdir(parents=True, exist_ok=True)
        for child in self.repo_path.iterdir():
            shutil.rmtree(child) if child.is_dir() else child.unlink()
        result = subprocess.run(
            ["git", "clone", "--branch", self.branch, url, str(self.repo_path)],
            capture_output=True,
            text=True,
            timeout=600,
            env=self._git_env(),
        )
        if result.returncode != 0:
            raise GitError(
                {
                    "error": "clone_failed",
                    "details": {"url": url, "stderr": result.stderr.strip()[:1000]},
                }
            )
        self._probe()

    def _check(self, result: subprocess.CompletedProcess[str], step: str) -> None:
        if result.returncode != 0:
            raise GitError(
                {
                    "error": "git_error",
                    "details": {"step": step, "stderr": result.stderr.strip()[:1000]},
                }
            )

    # ------------------------------------------------------------------

    def pull(self) -> None:
        """git pull --rebase origin <branch>. Conflict → abort rebase, GitError."""
        if not self.has_remote:
            return
        # Stamped before the attempt: a failing remote is retried after the age, not per read.
        self._pulled_at = time.monotonic()
        result = self._run("pull", "--rebase", "origin", self.branch, timeout=120)
        if result.returncode != 0:
            self._run("rebase", "--abort")
            raise GitError(
                {
                    "error": "merge_conflict",
                    "details": {
                        "message": "pull --rebase failed; resolve on desktop",
                        "stderr": result.stderr.strip()[:1000],
                    },
                }
            )

    def pull_due(self, max_age: float) -> bool:
        """True when there is a remote and the last pull attempt is at least max_age seconds old."""
        if not self.has_remote:
            return False
        return self._pulled_at is None or time.monotonic() - self._pulled_at >= max_age

    def commit_and_push(
        self, paths: list[str], message: str, author: tuple[str, str] | None = None
    ) -> dict[str, Any]:
        """Stage paths, commit, push (with one pull+retry on rejection).

        `author` (name, email) credits the user the change was made for; the
        configured identity stays the committer. Defaults to the configured
        identity for both. Returns {"committed": bool, "pushed": bool, "commit": sha|None}.
        """
        if not self.enabled:
            return {"committed": False, "pushed": False, "commit": None}

        self._check(self._run("add", "--", *paths), "add")

        status = self._run("status", "--porcelain")
        if not status.stdout.strip():
            return {"committed": False, "pushed": False, "commit": None}

        self._check(
            self._run(
                "commit",
                "-m",
                message,
                "--author={} <{}>".format(*(author or (self.author_name, self.author_email))),
            ),
            "commit",
        )
        sha = self._run("rev-parse", "HEAD").stdout.strip()

        if not self.has_remote:
            return {"committed": True, "pushed": False, "commit": sha}

        for attempt in (1, 2):
            push = self._run("push", "origin", self.branch, timeout=120)
            if push.returncode == 0:
                return {"committed": True, "pushed": True, "commit": sha}
            logger.warning(
                "push rejected",
                extra={"attempt": attempt, "stderr": push.stderr.strip()[:500]},
            )
            if attempt == 1:
                self.pull()  # raises merge_conflict if the rebase fails
                sha = self._run("rev-parse", "HEAD").stdout.strip()
        raise GitError(
            {
                "error": "push_failed",
                "details": {
                    "message": "push rejected twice; commit is local only",
                    "stderr": push.stderr.strip()[:1000],
                },
            }
        )

    def restore(self, paths: list[str]) -> None:
        """Put paths back as HEAD has them; remove ones HEAD lacks, and their emptied dirs."""
        for rel in paths:
            if self._run("cat-file", "-e", f"HEAD:{rel}").returncode == 0:
                self._check(self._run("checkout", "HEAD", "--", rel), "restore")
                continue
            target = self.repo_path / rel
            target.unlink(missing_ok=True)
            parent = target.parent
            while parent != self.repo_path and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent

    def commit_to_proposal(
        self, paths: list[str], message: str, author: tuple[str, str] | None, branch: str
    ) -> str:
        """Commit the working-tree state of `paths` on top of HEAD, push it as `branch`.

        Built in a throwaway index, so HEAD, the tracked branch and the real
        index never move. Only refs under PROPOSAL_PREFIX can be pushed.
        """
        ref = f"refs/heads/{branch}"
        valid = self._run("check-ref-format", ref).returncode == 0
        if not branch.startswith(PROPOSAL_PREFIX) or not valid:
            raise GitError({"error": "git_error", "details": {"step": "branch", "branch": branch}})
        if not self.has_remote:
            raise GitError({"error": "proposals_need_remote"})
        name, email = author or (self.author_name, self.author_email)
        with tempfile.TemporaryDirectory(prefix="proposal-") as tmp:
            index = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
            self._check(self._run("read-tree", "HEAD", env=index), "read-tree")
            for rel in paths:
                blob = self._run("hash-object", "-w", "--", rel)
                self._check(blob, "hash-object")
                info = f"100644,{blob.stdout.strip()},{rel}"
                self._check(
                    self._run("update-index", "--add", "--cacheinfo", info, env=index), "index"
                )
            tree = self._run("write-tree", env=index)
            self._check(tree, "write-tree")
        ident = {"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email}
        commit = self._run(
            "commit-tree", tree.stdout.strip(), "-p", "HEAD", "-m", message, env=ident
        )
        self._check(commit, "commit-tree")
        sha = commit.stdout.strip()
        self._check(self._run("push", "origin", f"{sha}:{ref}", timeout=120), "push")
        return sha

    def file_history(self, path: str, limit: int = 10) -> list[dict[str, Any]]:
        """Commits touching `path` (a file or directory), newest first.

        Each entry carries `files`: every path the commit touched, not just
        those under `path` (--full-diff), so callers can tell whether its
        message may describe paths the reader can't see.
        """
        if not self.enabled:
            return []
        result = self._run(
            "log",
            f"-{max(1, min(limit, 100))}",
            "--full-diff",
            "--name-only",
            "--format=%x1e%H%x1f%an%x1f%cI%x1f%s",
            "--",
            path,
        )
        if result.returncode != 0:
            return []
        entries = []
        for record in result.stdout.split("\x1e")[1:]:
            header, _, names = record.partition("\n")
            sha, author, date, message = header.split("\x1f", 3)
            entries.append(
                {
                    "commit": sha,
                    "author": author,
                    "date": date,
                    "message": message,
                    "files": [n for n in names.splitlines() if n],
                }
            )
        return entries

    def hard_reset_if_dirty(self) -> bool:
        """Reset a dirty tree to HEAD (startup recovery). Returns True if reset."""
        if not self.enabled:
            return False
        status = self._run("status", "--porcelain")
        if not status.stdout.strip():
            return False
        logger.warning(
            "dirty working tree at startup; hard-resetting",
            extra={"status": status.stdout.strip()[:2000]},
        )
        self._check(self._run("reset", "--hard", "HEAD"), "reset")
        self._check(self._run("clean", "-fd"), "clean")
        return True


def write_flow(store: NotesStore, git_ops: GitOps, change: Change) -> dict[str, Any]:
    """pull → mutate → commit/push. Caller must hold the process write lock."""
    try:
        git_ops.pull()
        store.refresh_all_updated_at()
        result = change.mutate()
        if "error" in result:
            return result
        paths, message = change.commit_paths(result), change.message(result)
        git_result = git_ops.commit_and_push(paths, message, change.author)
        return {**result, "git": git_result}
    except GitError as exc:
        # The tool-call log line only carries the status; record the git
        # stderr here so failures are diagnosable from docker logs.
        logger.warning("write failed", extra={"git_error": exc.payload})
        return exc.payload


def refresh_flow(store: NotesStore, git_ops: GitOps) -> None:
    """Pull so reads see what was pushed elsewhere. Caller must hold the process write lock.

    A failed pull is logged and the local copy keeps being served: reading
    must not depend on the remote being reachable.
    """
    try:
        git_ops.pull()
    except GitError as exc:
        logger.warning("pull before read failed; serving the local copy", extra=exc.payload)
    except subprocess.TimeoutExpired:
        logger.warning("pull before read timed out; serving the local copy")
    store.refresh_all_updated_at()


def propose_flow(
    store: NotesStore,
    git_ops: GitOps,
    change: Change,
    branch: str,
    open_pr: Callable[[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """pull → mutate → commit to a proposal branch → restore → open a PR.

    The working tree is restored whatever happens, so the tracked branch
    never sees the change. Caller must hold the process write lock.
    """
    try:
        git_ops.pull()
        store.refresh_all_updated_at()
        result = change.mutate()
        if "error" in result:
            return result
        paths = change.commit_paths(result)
        try:
            sha = git_ops.commit_to_proposal(paths, change.message(result), change.author, branch)
        finally:
            git_ops.restore(paths)
            for rel in paths:
                store.invalidate_updated_at(rel)
        pr = open_pr(branch, change.message(result))
        return {**result, "status": "proposed", "proposal": {"branch": branch, "commit": sha, **pr}}
    except GitError as exc:
        logger.warning("proposal failed", extra={"git_error": exc.payload})
        return exc.payload
