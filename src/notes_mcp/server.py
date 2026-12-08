"""FastMCP app and tool registration.

Read tools call the store directly, after a pull when the last one is older
than READ_PULL_SECONDS (`fresh`). Write tools run through `_locked_write`:
pull --rebase → mutate → add/commit/push, serialized by one process-wide
asyncio lock so concurrent tool calls can't interleave git operations. The
blocking git/filesystem work runs in a worker thread.

Tools are deliberately few: list, search and read; create, append and edit.
Nothing executes code, fetches URLs, deletes, moves or rewrites whole files.

Each write goes by its path's tier (access.py): WRITE_PATHS commit to the
tracked branch; PROPOSE_PATHS go to an atlas/proposals/ branch plus a pull
request that only a person merges; everything else is refused.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import Callable
from functools import wraps
from importlib.metadata import version as _package_version
from typing import Any

import anyio.to_thread
import uvicorn
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions
from mcp.server.fastmcp import FastMCP
from pydantic import AnyHttpUrl
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from notes_mcp import files, instructions, pages, resources
from notes_mcp.access import NONE, Grants, Tier, strictest
from notes_mcp.auth import SCOPES, GitHubUpstream, NotesOAuthProvider, callback_url
from notes_mcp.config import Settings
from notes_mcp.errors import error
from notes_mcp.git_ops import (
    Change,
    GitError,
    GitOps,
    propose_flow,
    refresh_flow,
    write_flow,
)
from notes_mcp.logging import logged_tool, logger, setup_logging
from notes_mcp.notes import NotesStore
from notes_mcp.owner import Owner, Principal
from notes_mcp.proposals import PullRequests, branch_name
from notes_mcp.signin import SignInWindow

VERSION = _package_version("notes-mcp")
# Per tool call. Notes are text; anything bigger is not a note.
MAX_WRITE_BYTES = 256 * 1024

settings = Settings.from_env()
grants = Grants.build(
    read=["**"],
    write=list(settings.write_paths),
    propose=list(settings.propose_paths),
    never=list(settings.never_paths),
)
owner = Owner(settings.oauth_state_dir / "owner.json", settings.owner_login, grants)
store = NotesStore(settings.notes_repo_path)
git_ops = GitOps(
    repo_path=settings.notes_repo_path,
    branch=settings.notes_repo_branch,
    author_name=settings.git_author_name,
    author_email=settings.git_author_email,
    token=settings.github_token,
)

pull_requests = PullRequests(
    settings.notes_repo_url, settings.github_token, settings.notes_repo_branch
)

_write_lock = asyncio.Lock()

auth_provider = NotesOAuthProvider(
    issuer_url=settings.public_url,
    resource_url=settings.resource_url,
    upstream=GitHubUpstream(
        settings.github_oauth_client_id,
        settings.github_oauth_client_secret,
        callback_url(settings.public_url),
    ),
    owner=owner,
    state_dir=settings.oauth_state_dir,
    window=SignInWindow.in_state_dir(settings.oauth_state_dir),
)

mcp = FastMCP(
    "notes",
    host=settings.host,
    port=settings.port,
    auth_server_provider=auth_provider,
    auth=AuthSettings(
        issuer_url=AnyHttpUrl(settings.public_url),
        resource_server_url=AnyHttpUrl(settings.resource_url),
        validate_token_resource=True,
        client_registration_options=ClientRegistrationOptions(
            enabled=True, valid_scopes=SCOPES, default_scopes=SCOPES
        ),
        required_scopes=SCOPES,
    ),
)


def _current_subject() -> str | None:
    """The authenticated user of the current tool call.

    Read from the HTTP request riding on the per-message request context,
    not the SDK's auth contextvar: a streamable HTTP session task inherits
    contextvars from the request that created it, so the contextvar can
    report a stale user.
    """
    try:
        request = mcp.get_context().request_context.request
    except ValueError:  # no request in flight
        return None
    user = request.scope.get("user") if isinstance(request, Request) else None
    return user.access_token.subject if isinstance(user, AuthenticatedUser) else None


# A request with no resolvable principal: sees and changes nothing.
_DENIED = Principal(subject="", name="", email="", grants=NONE)


def _principal() -> Principal:
    """Who is calling, re-resolved on every call."""
    subject = _current_subject()
    if subject is None:
        return _DENIED
    return owner.resolve(subject, owner.generation) or _DENIED


# ----------------------------------------------------------------------
# access control (see access.py)
#
# Every tool is wrapped by `guarded`, which declares which arguments name
# paths and how they are used, plus which arguments carry write content;
# the wrapper checks them before the tool runs. Tools that return many
# paths filter with _principal().grants themselves. Registration fails at
# import if any tool lacks a declaration.

_GUARDED: set[str] = set()
RESOURCE_PREFIX = f"{resources.RESOURCES_DIR}/"


def _permits(can: Callable[[str], bool], rel: str) -> bool:
    """`can` for the path and for where it really points (symlinks)."""
    if not can(rel):
        return False
    real = (store.repo_path / rel).resolve()
    if not real.is_relative_to(store.repo_path):
        return False
    real_rel = real.relative_to(store.repo_path).as_posix()
    return real_rel == rel or can(real_rel)


def _write_tier(grants: Grants, note_id: str) -> Tier | None:
    """The strictest tier over the note id and the file it writes; symlinks are never written."""
    tiers = []
    for rel in {note_id, store.md_relpath(note_id)}:
        target = store.repo_path / rel
        if target.resolve() != target.absolute() or not target.resolve().is_relative_to(
            store.repo_path
        ):
            return None
        tiers.append(grants.write_tier(rel))
    return strictest(*tiers)


def _too_large(bound: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any] | None:
    size = sum(len(str(bound.get(n) or "").encode()) for n in names)
    if size > MAX_WRITE_BYTES:
        return error("content_too_large", size=size, max_bytes=MAX_WRITE_BYTES)
    return None


def _check_paths(bound: dict[str, Any], principal: Principal, spec: dict[str, Any]) -> Any:
    grants = principal.grants
    for names, prefix, can, deny in (
        (spec["read"], "", grants.can_read, lambda v: error("note_not_found", note_id=v)),
        (
            spec["resources_read"],
            RESOURCE_PREFIX,
            grants.can_read,
            lambda v: error("resource_not_found", resource_id=v),
        ),
    ):
        for name in names:
            value = bound.get(name)
            if not isinstance(value, str) or not _permits(can, prefix + value):
                return deny(value)
    for name in spec["write"]:
        value = bound.get(name)
        if not isinstance(value, str) or _write_tier(grants, value) is None:
            return error("forbidden", note_id=value, reason="this path can't be changed here")
    return None


def guarded(
    *,
    read: tuple[str, ...] = (),
    write: tuple[str, ...] = (),
    resources_read: tuple[str, ...] = (),
    content: tuple[str, ...] = (),
    filters_output: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare a tool's access needs by argument name.

    Unreadable paths answer exactly like missing ones (no existence leak).
    Unwritable paths get `forbidden`, the same whether or not they exist.
    `content` names the arguments counted against MAX_WRITE_BYTES.
    """
    assert read or write or resources_read or filters_output, "guarded() needs a declaration"
    spec = {"read": read, "write": write, "resources_read": resources_read}

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        sig = inspect.signature(fn)

        def check(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any] | None:
            bound = sig.bind_partial(*args, **kwargs).arguments
            return _check_paths(bound, _principal(), spec) or _too_large(bound, content)

        if inspect.iscoroutinefunction(fn):

            @wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                if denied := check(args, kwargs):
                    return denied
                return await fn(*args, **kwargs)

            wrapper: Callable[..., Any] = async_wrapper
        else:

            @wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                if denied := check(args, kwargs):
                    return denied
                return fn(*args, **kwargs)

            wrapper = sync_wrapper
        _GUARDED.add(getattr(fn, "__name__", "tool"))
        return wrapper

    return decorate


def _assert_all_tools_guarded() -> None:
    unguarded = {t.name for t in mcp._tool_manager.list_tools()} - _GUARDED
    if unguarded:
        raise RuntimeError(f"tools registered without an access declaration: {sorted(unguarded)}")


async def _write(note_id: str, mutate: Callable[[], dict[str, Any]], verb: str) -> dict[str, Any]:
    """Commit to the tracked branch, or propose via a pull request, by the path's tier."""
    principal = _principal()
    tier = _write_tier(principal.grants, note_id)
    if tier is None:
        return error("forbidden", note_id=note_id, reason="this path can't be changed here")
    change = Change(
        mutate,
        lambda _: [store.md_relpath(note_id)],
        lambda _: (
            f"{verb} {note_id}" if tier is Tier.WRITE else f"Proposal: {verb.lower()} {note_id}"
        ),
        (principal.name, principal.email) if principal.subject else None,
    )
    async with _write_lock:
        if tier is Tier.WRITE:
            return await anyio.to_thread.run_sync(write_flow, store, git_ops, change)
        return await anyio.to_thread.run_sync(
            propose_flow,
            store,
            git_ops,
            change,
            branch_name(note_id),
            lambda branch, title: pull_requests.open(
                branch, title, path=note_id, owner=principal.name
            ),
        )


async def _refresh_if_due() -> None:
    if not git_ops.pull_due(settings.read_pull_seconds):
        return
    async with _write_lock:
        # Checked again: another call may have pulled while this one waited for the lock.
        if git_ops.pull_due(settings.read_pull_seconds):
            await anyio.to_thread.run_sync(refresh_flow, store, git_ops)


def fresh(fn: Callable[..., dict[str, Any]]) -> Callable[..., Any]:
    """Read-tool decorator: pull first when the local copy is older than READ_PULL_SECONDS."""

    @wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        await _refresh_if_due()
        return fn(*args, **kwargs)

    return wrapper


# ----------------------------------------------------------------------
# read tools


@mcp.tool()
@logged_tool
@guarded(filters_output=True)
@fresh
def list_notes(filter: str | None = None) -> dict[str, Any]:
    """List all notes as {id, title, tags, updated_at, path}, newest first.

    A note is either a bare markdown file (id like "notes/inbox.md") or a
    folder containing index.md (id like "projects/atlas"). `filter` is an
    optional substring matched (case-insensitively) against id, title, tags.
    """
    grants = _principal().grants
    listing = store.list_notes(filter)
    listing["notes"] = [n for n in listing["notes"] if _permits(grants.can_read, n["id"])]
    return listing


@mcp.tool()
@logged_tool
@guarded(read=("note_id",))
@fresh
def read_note(note_id: str) -> dict[str, Any]:
    """Read a note: its markdown content, frontmatter, and sibling files.

    `note_id` is the note's path relative to the repo root, as returned by
    list_notes.
    """
    return store.read_note(note_id)


@mcp.tool()
@logged_tool
@guarded(filters_output=True)
@fresh
def search_notes(query: str, max_results: int = 20) -> dict[str, Any]:
    """Search all notes; the first step whenever an answer depends on what the notes know.

    Use it when a question involves the owner's people, projects, decisions,
    preferences or past work and the conversation doesn't already hold the
    answer. Matching is literal (ripgrep, smart-case): pass one to three
    distinctive words or a name, not a sentence, and try a variant when
    nothing matches. Returns matches as {note_id, file, line_number, snippet} with ±2 lines
    of context around each match. Binary files are skipped.
    """
    grants = _principal().grants
    return store.search_notes(query, max_results, allow=lambda rel: _permits(grants.can_read, rel))


@mcp.tool()
@logged_tool
@guarded(read=("note_id",))
@fresh
def read_note_file(
    note_id: str, filename: str, start_line: int | None = None, limit: int = 500
) -> dict[str, Any]:
    """Read an attached file from a folder note.

    `filename` is relative to the note folder as listed by read_note. Text
    comes back as utf-8 `content`; binary as base64 `content_b64`. For large
    text files pass start_line to read a window (limit lines, max 2000).
    """
    return files.read_note_file(store, note_id, filename, start_line, limit)


@mcp.tool()
@logged_tool
@guarded(read=("note_id",))
@fresh
def note_history(note_id: str, limit: int = 10) -> dict[str, Any]:
    """List the git commits that touched a note, newest first.

    Returns {history: [{commit, author, date, message}]}.
    """
    if err := store.check_note(note_id):
        return err
    path = note_id if not note_id.endswith(".md") else store.md_relpath(note_id)
    history = git_ops.file_history(path, limit)
    for entry in history:
        entry.pop("files")
    return {"history": history}


@mcp.tool()
@logged_tool
@guarded(filters_output=True)
@fresh
def list_resources() -> dict[str, Any]:
    """List imported reference documents (articles, specs, papers).

    Read them with read_resource (ranged). Returns
    {resources: [{id, title, source, fidelity, retrieved, size, updated_at}]}.
    """
    grants = _principal().grants
    listing = resources.list_resources(store)
    listing["resources"] = [
        r for r in listing["resources"] if _permits(grants.can_read, RESOURCE_PREFIX + r["id"])
    ]
    return listing


@mcp.tool()
@logged_tool
@guarded(resources_read=("resource_id",))
@fresh
def read_resource(resource_id: str, start_line: int = 1, limit: int = 200) -> dict[str, Any]:
    """Read a window of a resource document (never the whole thing).

    Returns {content, start_line, end_line, total_lines}; page by advancing
    start_line.
    """
    return resources.read_resource(store, resource_id, start_line, limit)


# ----------------------------------------------------------------------
# write tools (one git commit each, to the tracked branch or a proposal branch)


@mcp.tool()
@logged_tool
@guarded(write=("note_id",), content=("title",))
async def create_note(
    note_id: str,
    title: str,
    tags: list[str] | None = None,
    template: str | None = None,
) -> dict[str, Any]:
    """Create a new note from a template.

    Only when no existing note fits: search first, and prefer append_to_note.
    A `note_id` ending in .md (e.g. "notes/new-idea.md") creates a single
    markdown file; otherwise a folder note with index.md is created.
    `template` names a file in the repo's .templates/ directory; omit it to
    use the built-in default. Fails if the note already exists. Notes and
    working files are committed directly; instructions, context, rules,
    skills and docs come back as a pull request for Folef to review
    (status "proposed"); other paths are refused.
    """
    return await _write(
        note_id, lambda: store.create_note(note_id, title, tags, template), "Create"
    )


@mcp.tool()
@logged_tool
@guarded(write=("note_id",), content=("content", "section"))
async def append_to_note(note_id: str, content: str, section: str | None = None) -> dict[str, Any]:
    """Append markdown content to a note: the usual way to file something.

    Use it, without asking first, for a lasting decision, fact, open thread or
    lesson: one or two lines, dated, with the source, in the note it belongs
    to, or notes/inbox.md when unsure.

    With `section`, the content is appended at the end of that heading's
    section (the heading is created at the end of the note if absent).
    Without it, content is appended to the end of the file. Review-only
    paths come back as a pull request (status "proposed").
    """
    return await _write(
        note_id, lambda: store.append_to_note(note_id, content, section), "Append to"
    )


@mcp.tool()
@logged_tool
@guarded(write=("note_id",), content=("old_str", "new_str"))
async def edit_note(note_id: str, old_str: str, new_str: str) -> dict[str, Any]:
    """Replace exactly one occurrence of old_str with new_str in a note.

    Fails with a structured error if old_str matches zero or multiple
    times; include enough surrounding context to make it unique. Review-only
    paths come back as a pull request (status "proposed").
    """
    return await _write(note_id, lambda: store.edit_note(note_id, old_str, new_str), "Edit")


_assert_all_tools_guarded()


@mcp.custom_route("/health", methods=["GET"])  # type: ignore[untyped-decorator]
async def health(request: Request) -> Response:
    """Unauthenticated liveness probe: 200 iff the working tree is readable."""
    if settings.notes_repo_path.is_dir() and os.access(settings.notes_repo_path, os.R_OK):
        return JSONResponse({"status": "ok"})
    return JSONResponse({"status": "repo_unreadable"}, status_code=503)


pages.register(mcp, auth_provider)


def _prepare_repo() -> None:
    if git_ops.enabled and not git_ops.head_valid() and settings.notes_repo_url:
        logger.warning("repo has no valid HEAD (interrupted clone?); re-cloning")
        git_ops.clone(settings.notes_repo_url)
    if not git_ops.enabled and settings.notes_repo_url:
        logger.info("cloning notes repo")
        git_ops.clone(settings.notes_repo_url)
    if git_ops.enabled:
        if git_ops.hard_reset_if_dirty():
            logger.warning("recovered dirty working tree at startup")
        git_ops.pull()


def _apply_instructions() -> bool:
    """Set the MCP instructions once the repo is in place; True if the owner's file was used."""
    owner_text = instructions.owner_text(
        settings.notes_repo_path, settings.instructions_path, grants
    )
    # FastMCP takes instructions at construction, before the repo exists; set them now.
    mcp._mcp_server.instructions = instructions.build(
        settings.write_paths, settings.propose_paths, owner_text
    )
    return owner_text is not None


def main() -> None:
    setup_logging(settings.log_level)
    settings.validate_startup()
    try:
        _prepare_repo()
    except GitError as exc:
        logger.error("startup git setup failed", extra=exc.payload)
        raise SystemExit(1) from exc
    if not git_ops.enabled:
        logger.error("the notes repo is not a git repository; refusing to start")
        raise SystemExit(1)
    has_owner_text = _apply_instructions()
    logger.info(
        "starting notes-mcp",
        extra={
            "version": VERSION,
            "host": settings.host,
            "port": settings.port,
            "branch": git_ops.branch,
            "write_paths": list(settings.write_paths),
            "propose_paths": list(settings.propose_paths),
            "never_paths": list(settings.never_paths),
            "instructions_file": has_owner_text,
        },
    )
    app = mcp.streamable_http_app()
    uvicorn.run(app, host=settings.host, port=settings.port, log_config=None, proxy_headers=False)


if __name__ == "__main__":
    main()
