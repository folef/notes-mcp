"""read_note_file: read an attached file from a folder note."""

from __future__ import annotations

import base64
from typing import Any

from notes_mcp.errors import error
from notes_mcp.notes import NotesStore, is_file_note

# Sanity cap on what a read returns.
MAX_FILE_BYTES = 20 * 1024 * 1024


def read_note_file(
    store: NotesStore,
    note_id: str,
    filename: str,
    start_line: int | None = None,
    limit: int = 500,
) -> dict[str, Any]:
    """Return a file's content from a folder note (utf-8 text or base64).

    `filename` is relative to the note folder and may include subdirectories
    (e.g. "scripts/analyze.py"), matching the names read_note lists.
    """
    if err := store.check_note(note_id):
        return err
    if is_file_note(note_id):
        return error(
            "not_a_folder_note",
            note_id=note_id,
            reason="file notes have no attached files; use read_note for the body",
        )
    parts = filename.replace("\\", "/").split("/")
    if not filename.strip() or any(not p or p.startswith(".") or p == ".." for p in parts):
        return error(
            "invalid_filename",
            filename=filename,
            reason="path must be relative, without dot segments",
        )
    note_dir = store.note_dir(note_id).resolve()
    path = (note_dir / filename).resolve()
    if not path.is_relative_to(note_dir):
        return error("invalid_filename", filename=filename, reason="path escapes the note folder")
    if not path.is_file():
        return error("file_not_found", note_id=note_id, filename=filename)
    data = path.read_bytes()
    if len(data) > MAX_FILE_BYTES:
        return error("file_too_large", size=len(data), max_bytes=MAX_FILE_BYTES)
    from notes_mcp.notes import _file_type

    meta = {
        "note_id": note_id,
        "filename": filename,
        "size": len(data),
        "type": _file_type(filename),
    }
    try:
        if b"\x00" in data:  # NUL byte = binary, even if it decodes (git's heuristic)
            raise UnicodeDecodeError("utf-8", data, 0, 1, "binary content")
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return {**meta, "encoding": "base64", "content_b64": base64.b64encode(data).decode()}
    if start_line is None:
        return {**meta, "encoding": "utf-8", "content": text}
    lines = text.splitlines()
    start = max(1, start_line)
    window = lines[start - 1 : start - 1 + max(1, min(limit, 2000))]
    return {
        **meta,
        "encoding": "utf-8",
        "content": "\n".join(window),
        "start_line": start,
        "end_line": start + len(window) - 1,
        "total_lines": len(lines),
    }
