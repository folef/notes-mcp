"""Tests for the resource classification (resources.py + notes-side integration)."""

from __future__ import annotations

from pathlib import Path

from notes_mcp.notes import NotesStore
from notes_mcp.resources import list_resources, read_resource


def seed_resource(store: NotesStore, body: str = "") -> None:
    content = (
        "---\ntitle: Austral Spec\nsource: https://austral-lang.org/spec\n"
        "retrieved: 2026-07-06\nfidelity: verbatim\n---\n\n# Austral Spec\n\n" + body
    )
    write_resource(store, "maeve/austral-spec.md", content)


def write_resource(store: NotesStore, resource_id: str, content: str) -> None:
    path = store.repo_path / "resources" / resource_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if content.endswith("\n") else content + "\n")


def test_add_list_roundtrip(store: NotesStore) -> None:
    seed_resource(store)
    listing = list_resources(store)["resources"]
    assert len(listing) == 1
    entry = listing[0]
    assert entry["id"] == "maeve/austral-spec.md"
    assert entry["title"] == "Austral Spec"
    assert entry["source"] == "https://austral-lang.org/spec"
    assert entry["fidelity"] == "verbatim"
    assert entry["retrieved"] == "2026-07-06"


def test_validation(store: NotesStore) -> None:
    assert read_resource(store, "../evil.md")["error"] == "invalid_resource_id"
    assert read_resource(store, "maeve/spec.pdf")["error"] == "invalid_resource_id"
    assert read_resource(store, ".hidden/spec.md")["error"] == "invalid_resource_id"
    assert read_resource(store, "maeve/ghost.md")["error"] == "resource_not_found"


def test_read_resource_paging(store: NotesStore) -> None:
    body = "\n".join(f"line {i}" for i in range(1, 501))
    write_resource(store, "book.md", body)
    page = read_resource(store, "book.md", start_line=101, limit=50)
    assert page["start_line"] == 101 and page["end_line"] == 150
    assert page["total_lines"] == 500
    assert page["content"].splitlines()[0] == "line 101"
    tail = read_resource(store, "book.md", start_line=499, limit=50)
    assert tail["end_line"] == 500


def test_resources_are_not_notes(store: NotesStore) -> None:
    seed_resource(store)
    ids = [n["id"] for n in store.list_notes()["notes"]]
    assert not any(i.startswith("resources/") for i in ids)


def test_reserved_dir_blocks_note_tools(store: NotesStore) -> None:
    assert store.create_note("resources/x", "X")["error"] == "invalid_note_id"
    assert store.create_note("resources/x.md", "X")["error"] == "invalid_note_id"


def test_search_attributes_resources(store: NotesStore) -> None:
    seed_resource(store, "linear types are affine plus relevance\n")
    hits = store.search_notes("linear types are affine")["results"]
    assert len(hits) == 1
    assert hits[0]["resource_id"] == "maeve/austral-spec.md"
    assert hits[0]["note_id"] is None


def test_list_notes_surfaces_index_flag(store: NotesStore, repo: Path) -> None:
    (repo / "canon.md").write_text("---\nindex: true\n---\n\n# Canon\n")
    (repo / "scratch.md").write_text("# Scratch\n")
    notes = {n["id"]: n["indexed"] for n in store.list_notes()["notes"]}
    assert notes["canon.md"] is True
    assert notes["scratch.md"] is False


def test_read_note_file_ranged(store: NotesStore, repo: Path) -> None:
    from notes_mcp.files import read_note_file

    big = "\n".join(f"row {i}" for i in range(1, 301))
    (repo / "cycling-analysis" / "data.txt").write_text(big)
    window = read_note_file(store, "cycling-analysis", "data.txt", start_line=100, limit=10)
    assert window["content"].splitlines() == [f"row {i}" for i in range(100, 110)]
    assert window["total_lines"] == 300
    whole = read_note_file(store, "cycling-analysis", "data.txt")
    assert len(whole["content"].splitlines()) == 300
