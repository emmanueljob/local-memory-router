"""Read the PoC's flat Markdown front matter and build immutable SQLite snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from .types import MemoryRouterError

ID = re.compile(r"[a-z][a-z0-9_-]{0,79}")
REQUIRED = {"id", "project", "slot", "status", "effective_from"}
OPTIONAL = {"effective_to", "supersedes", "review_by"}
MAX_NOTE_BYTES = 65536

SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE records (
    id TEXT PRIMARY KEY, path TEXT UNIQUE, project TEXT, slot TEXT, status TEXT,
    effective_from TEXT, effective_to TEXT, review_by TEXT, sha256 TEXT,
    value_line INTEGER, excerpt TEXT
);
CREATE INDEX record_lookup ON records(project, slot, effective_from);
CREATE TABLE sources (id TEXT PRIMARY KEY, content BLOB NOT NULL);
CREATE VIRTUAL TABLE search USING fts5(id UNINDEXED, title, body);
"""


@dataclass(frozen=True)
class Catalog:
    projects: dict[str, tuple[str, ...]]
    slots: dict[str, tuple[str, ...]]

    @classmethod
    def read(cls, raw: str) -> Catalog:
        try:
            data = json.loads(raw)
            if not isinstance(data, dict) or set(data) != {"projects", "slots"}:
                raise ValueError("expected precisely projects and slots")
            groups = []
            for group in ("projects", "slots"):
                aliases = data[group]
                if not isinstance(aliases, dict) or not aliases:
                    raise ValueError(f"{group} must be a nonempty mapping")
                result = {}
                for key, names in aliases.items():
                    if not ID.fullmatch(key) or not isinstance(names, list) or not names:
                        raise ValueError(f"invalid alias entry {key}")
                    if any(not isinstance(name, str) or not name.strip() for name in names):
                        raise ValueError(f"invalid alias for {key}")
                    result[key] = tuple(names)
                groups.append(result)
            return cls(*groups)
        except (ValueError, TypeError) as exc:
            raise MemoryRouterError(f"Invalid catalog: {exc}") from exc

    def canonical_json(self) -> str:
        return json.dumps({"projects": self.projects, "slots": self.slots},
                          ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class Note:
    id: str
    path: str
    project: str
    slot: str
    status: str
    effective_from: date
    effective_to: date | None
    review_by: date | None
    supersedes: str | None
    sha256: str
    value_line: int
    excerpt: str
    title: str
    body: str
    raw: bytes


def source_lines(raw: bytes) -> list[str]:
    return [line.removesuffix("\r") for line in raw.decode("utf-8").split("\n")]


def iso_date(value: str) -> date:
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("dates must use YYYY-MM-DD")
    return parsed


def parse_note(path: str, raw: bytes, catalog: Catalog) -> Note:
    try:
        if len(raw) > MAX_NOTE_BYTES:
            raise ValueError("note exceeds 64 KiB")
        lines = source_lines(raw)
        if not lines or lines[0] != "---":
            raise ValueError("expected flat front matter between --- lines")
        end = lines.index("---", 1)
        fields = {}
        for line in lines[1:end]:
            key, colon, value = line.partition(":")
            value = value.strip()
            if not colon or key in fields or not value:
                raise ValueError(f"invalid metadata line {line!r}")
            fields[key] = value
        absent = REQUIRED - fields.keys()
        unknown = fields.keys() - REQUIRED - OPTIONAL
        if absent or unknown:
            raise ValueError(f"missing fields {sorted(absent)}; unknown fields {sorted(unknown)}")
        ids = ("id", "project", "slot", "supersedes")
        if any(key in fields and not ID.fullmatch(fields[key]) for key in ids):
            raise ValueError("IDs must use lowercase letters, digits, underscores or hyphens")
        if fields["project"] not in catalog.projects or fields["slot"] not in catalog.slots:
            raise ValueError("unknown project or fact slot")
        if fields["status"] not in {"approved", "draft"}:
            raise ValueError("status must be approved or draft")
        start = iso_date(fields["effective_from"])
        finish = iso_date(fields["effective_to"]) if "effective_to" in fields else None
        review = iso_date(fields["review_by"]) if "review_by" in fields else None
        if (finish is not None and finish <= start) or (review is not None and review < start):
            raise ValueError("invalid effective interval or review date")
        body_lines = lines[end + 1:]
        values = [(number, line) for number, line in enumerate(body_lines, end + 2)
                  if line.startswith("Value:")]
        if len(values) != 1 or not values[0][1][len("Value:"):].strip():
            raise ValueError("expected exactly one nonempty Value: line")
        value_line, excerpt = values[0]
        if any(ord(char) < 32 and char != "\t" for char in excerpt):
            raise ValueError("control character in Value: line")
        title = next((line[2:].strip() for line in body_lines if line.startswith("# ")), "")
        return Note(fields["id"], path, fields["project"], fields["slot"], fields["status"],
                    start, finish, review, fields.get("supersedes"), hashlib.sha256(raw).hexdigest(),
                    value_line, excerpt, title, "\n".join(body_lines), raw)
    except (ValueError, UnicodeError) as exc:
        raise MemoryRouterError(f"{path}: {exc}") from exc


def _revisions(notes: list[Note]) -> list[Note]:
    by_id = {note.id: note for note in notes}
    if len(by_id) != len(notes):
        raise MemoryRouterError("Duplicate record ID.")
    closure = {}
    for note in notes:
        if not note.supersedes:
            continue
        previous = by_id.get(note.supersedes)
        if (previous is None or (note.project, note.slot) != (previous.project, previous.slot)
                or note.effective_from <= previous.effective_from
                or (note.status == "approved" and previous.status != "approved")):
            raise MemoryRouterError(f"{note.path}: invalid supersedes link {note.supersedes!r}")
        # Strictly increasing successor dates also rule out cycles.
        if note.status == "approved":
            current_end = closure.get(previous.id, previous.effective_to)
            closure[previous.id] = min(current_end, note.effective_from) if current_end else note.effective_from
    return [replace(note, effective_to=closure[note.id]) if note.id in closure else note
            for note in notes]


def build_index(corpus: Path, target: Path) -> tuple[str, int]:
    corpus = corpus.resolve()
    target = target.absolute()
    if target.exists() and not target.is_file():
        raise MemoryRouterError("The index destination must be a file.")
    if target.is_symlink() or target.resolve().is_relative_to(corpus):
        raise MemoryRouterError("Choose a database destination outside the Markdown sources.")
    try:
        catalog_file = corpus / "catalog.json"
        paths = sorted(corpus.rglob("*"))
        if any(path.is_symlink() for path in paths):
            raise MemoryRouterError("The corpus contains a symbolic link.")
        catalog = Catalog.read(catalog_file.read_text(encoding="utf-8"))
        notes = []
        for path in paths:
            if path.suffix.lower() != ".md" or not path.is_file():
                continue
            with path.open("rb") as source:
                raw = source.read(MAX_NOTE_BYTES + 1)
            notes.append(parse_note(path.relative_to(corpus).as_posix(), raw, catalog))
        if not notes:
            raise MemoryRouterError("The corpus contains no Markdown notes.")
        notes = _revisions(notes)
        canonical = catalog.canonical_json()
        manifest = json.dumps([1, canonical, [(note.path, note.sha256) for note in notes]],
                              ensure_ascii=False, separators=(",", ":"))
        snapshot = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, filename = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        os.close(handle)
        temporary = Path(filename)
        try:
            db = sqlite3.connect(temporary)
            try:
                db.executescript(SCHEMA)
                with db:
                    db.executemany("INSERT INTO metadata VALUES (?, ?)",
                                   [("schema", "1"), ("snapshot", snapshot), ("catalog", canonical)])
                    for note in notes:
                        db.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                            note.id, note.path, note.project, note.slot, note.status,
                            note.effective_from.isoformat(),
                            note.effective_to.isoformat() if note.effective_to else None,
                            note.review_by.isoformat() if note.review_by else None,
                            note.sha256, note.value_line, note.excerpt,
                        ))
                        db.execute("INSERT INTO sources VALUES (?, ?)", (note.id, note.raw))
                        db.execute("INSERT INTO search VALUES (?, ?, ?)", (note.id, note.title, note.body))
            finally:
                db.close()
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return snapshot, len(notes)
    except (OSError, sqlite3.Error, UnicodeError) as exc:
        raise MemoryRouterError(f"Could not build index: {exc}") from exc
