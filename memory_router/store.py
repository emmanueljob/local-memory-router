"""The scoped retrieval interface and its read-only SQLite implementation."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Protocol

from .corpus import Catalog, source_lines
from .types import Batch, Citation, EvidenceBudget, Fact, Lookup, MemoryRouterError


class EvidenceStore(Protocol):
    snapshot_id: str
    catalog: Catalog

    def keyword(self, *, lookups: tuple[Lookup, ...], terms: tuple[str, ...],
                as_of: date, budget: EvidenceBudget, project: str | None = None) -> Batch: ...

    def exact(self, *, lookups: tuple[Lookup, ...], budget: EvidenceBudget) -> Batch: ...


class SQLiteStore:
    """One already-authorized, immutable index. Open a store per consumer."""

    def __init__(self, path: Path):
        self._uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        try:
            with closing(self._connect()) as db:
                metadata = dict(db.execute("SELECT key, value FROM metadata"))
            if metadata.get("schema") != "1":
                raise MemoryRouterError("Unsupported index schema.")
            self.snapshot_id = metadata["snapshot"]
            self.catalog = Catalog.read(metadata["catalog"])
        except (sqlite3.Error, KeyError) as exc:
            raise MemoryRouterError(f"Unavailable memory index: {exc}") from exc

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._uri, uri=True)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _eligible(db: sqlite3.Connection, lookup: Lookup) -> tuple[sqlite3.Row | None, str | None]:
        at = lookup.at.isoformat()
        rows = db.execute("""
            SELECT * FROM records WHERE project=? AND slot=? AND effective_from<=?
            AND (effective_to IS NULL OR ?<effective_to) ORDER BY id
        """, (lookup.project, lookup.slot, at, at)).fetchall()
        active = [row for row in rows if row["status"] == "approved"
                  and (row["review_by"] is None or at <= row["review_by"])]
        versions = {}
        for row in active:
            key = row["effective_from"], row["effective_to"], row["review_by"], row["excerpt"].strip()
            versions.setdefault(key, row)
        if len(versions) > 1:
            return None, "conflicting_records"
        if versions:
            return next(iter(versions.values())), None
        statuses = {row["status"] for row in rows}
        if ("approved" in statuses or db.execute(
                "SELECT 1 FROM records WHERE project=? AND slot=? AND effective_from<=? "
                "AND status='approved' LIMIT 1", (lookup.project, lookup.slot, at)).fetchone()):
            return None, "stale_record"
        return None, "draft_only" if "draft" in statuses else "not_found"

    @staticmethod
    def _read_fact(db: sqlite3.Connection, row: sqlite3.Row, at: date,
                   budget: EvidenceBudget) -> Fact | None:
        begin = time.perf_counter_ns()
        try:
            line = row["value_line"]
            citation = Citation(row["path"], row["id"], row["sha256"], line, line, row["excerpt"])
            if not budget.admit(citation):
                return None
            source = db.execute("SELECT content FROM sources WHERE id=?", (row["id"],)).fetchone()
            if source is None:
                raise MemoryRouterError("The index is missing a citation source.")
            raw = source["content"]
            lines = source_lines(raw)
            if (hashlib.sha256(raw).hexdigest() != citation.sha256 or line < 1
                    or line > len(lines) or lines[line - 1] != citation.excerpt
                    or not citation.excerpt.startswith("Value:")):
                raise MemoryRouterError("The index contains an invalid citation.")
            return Fact(row["project"], row["slot"], at.isoformat(), citation.excerpt[6:].strip(), citation)
        finally:
            budget.usage.validation_ms += (time.perf_counter_ns() - begin) / 1_000_000

    @staticmethod
    def _fts(terms: tuple[str, ...]) -> str:
        return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)

    def keyword(self, *, lookups: tuple[Lookup, ...], terms: tuple[str, ...],
                as_of: date, budget: EvidenceBudget, project: str | None = None) -> Batch:
        return self._lookup(lookups, self._fts(terms), as_of, budget, project)

    def exact(self, *, lookups: tuple[Lookup, ...], budget: EvidenceBudget) -> Batch:
        return self._lookup(lookups, None, None, budget)

    def _lookup(self, lookups: tuple[Lookup, ...], query: str | None,
                as_of: date | None, budget: EvidenceBudget, project: str | None = None) -> Batch:
        if len(lookups) > 2 or (as_of is None and not lookups):
            raise MemoryRouterError("Invalid retrieval batch.")
        hits = []
        issues = {}
        candidates = 0
        try:
            with self._reader() as db:
                if not lookups:
                    assert as_of is not None
                    if not query:
                        return Batch()
                    at = as_of.isoformat()
                    rows = db.execute("""
                        SELECT records.* FROM search JOIN records ON records.id=search.id
                        WHERE search MATCH ? AND status='approved' AND effective_from<=?
                        AND (? IS NULL OR records.project=?)
                        AND (effective_to IS NULL OR ?<effective_to)
                        AND (review_by IS NULL OR ?<=review_by)
                        ORDER BY bm25(search, 0.0, 2.0, 1.0), records.id LIMIT 2
                    """, (query, at, project, project, at, at))
                    for row in rows:
                        candidates += 1
                        key = Lookup(row["project"], row["slot"], as_of)
                        eligible, _ = self._eligible(db, key)
                        if eligible is not None and eligible["id"] == row["id"]:
                            hit = self._read_fact(db, row, as_of, budget)
                            if hit:
                                hits.append(hit)
                    return Batch(tuple(hits), candidates=candidates)
                for key in lookups:
                    row, issue = self._eligible(db, key)
                    if issue:
                        issues[key] = issue
                        continue
                    assert row is not None
                    if query is not None and (not query or db.execute("""
                        SELECT 1 FROM search WHERE search MATCH ? AND id=?
                    """, (query, row["id"])).fetchone() is None):
                        issues[key] = "keyword_miss"
                        continue
                    candidates += 1
                    hit = self._read_fact(db, row, key.at, budget)
                    if hit:
                        hits.append(hit)
                    else:
                        issues[key] = "budget_exhausted"
        except (sqlite3.Error, UnicodeError) as exc:
            raise MemoryRouterError(f"Memory lookup failed: {exc}") from exc
        return Batch(tuple(hits), issues, candidates)

    def _reader(self):
        # The identity check detects an atomic rebuild between routing rounds.
        return _SnapshotReader(self._connect, self.snapshot_id)


class _SnapshotReader:
    def __init__(self, connect, snapshot_id: str):
        self._connect = connect
        self._snapshot_id = snapshot_id

    def __enter__(self):
        self._db = self._connect()
        try:
            row = self._db.execute("SELECT value FROM metadata WHERE key='snapshot'").fetchone()
            if row is None or row["value"] != self._snapshot_id:
                raise MemoryRouterError("The index was rebuilt. Open a new store for the new snapshot.")
            return self._db
        except BaseException:
            self._db.close()
            raise

    def __exit__(self, *_):
        self._db.close()
