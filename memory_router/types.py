"""Public contract and the shared per-turn evidence budget."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Literal

REFERENCE_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
MAX_ROUNDS = 2
MAX_EXCERPTS = 4
MAX_TOKENS = 600
MAX_BYTES = 2400


class MemoryRouterError(Exception):
    """An invalid request, corpus, or unavailable memory index."""


@dataclass(frozen=True)
class Exchange:
    user: str
    assistant: str = ""


@dataclass(frozen=True)
class RouteRequest:
    message: str
    as_of: date
    history: tuple[Exchange, ...] = ()

    def bounded_history(self) -> tuple[Exchange, ...]:
        if not self.message.strip() or len(self.message) > 500:
            raise MemoryRouterError("The current message must contain 1 to 500 characters.")
        if type(self.as_of) is not date:
            raise MemoryRouterError("as_of must be a calendar date.")
        remaining = 1200
        pairs = []
        for pair in reversed(self.history[-2:]):
            if len(pair.user) > remaining:
                break
            assistant = pair.assistant[:remaining - len(pair.user)]
            pairs.append(Exchange(pair.user, assistant))
            remaining -= len(pair.user) + len(assistant)
        return tuple(reversed(pairs))


@dataclass(frozen=True, order=True)
class Lookup:
    project: str
    slot: str
    at: date


@dataclass(frozen=True)
class Citation:
    path: str
    record_id: str
    sha256: str
    start_line: int
    end_line: int
    excerpt: str

    @property
    def label(self) -> str:
        span = f"L{self.start_line}"
        if self.end_line != self.start_line:
            span += f"-L{self.end_line}"
        return f"{self.path}#{span}"

    @property
    def evidence(self) -> str:
        return f"{self.label}\n{self.excerpt}"


@dataclass(frozen=True)
class Fact:
    project: str
    slot: str
    effective_on: str
    value: str
    citation: Citation


@dataclass(frozen=True)
class Batch:
    hits: tuple[Fact, ...] = ()
    issues: dict[Lookup, str] = field(default_factory=dict)
    candidates: int = 0


@dataclass(frozen=True)
class SearchTrace:
    method: str
    terms: tuple[str, ...]
    targets: tuple[str, ...]
    candidates: int
    selected_ids: tuple[str, ...]
    issues: dict[str, str]
    elapsed_ms: float


@dataclass
class Usage:
    rounds: int = 0
    candidates: int = 0
    excerpts_examined: int = 0
    reference_tokens_examined: int = 0
    reference_tokens_emitted: int = 0
    evidence_bytes_examined: int = 0
    evidence_bytes_emitted: int = 0
    oversized_excerpts: int = 0
    planning_ms: float = 0.0
    search_ms: float = 0.0
    validation_ms: float = 0.0
    total_ms: float = 0.0
    model_invoked: bool = False
    model_prompt_tokens: int | None = None
    model_generation_tokens: int | None = None
    model_ms: float = 0.0
    model_fallback: str | None = None


@dataclass
class EvidenceBudget:
    usage: Usage
    _seen: set[str] = field(default_factory=set)
    _admitted: set[Citation] = field(default_factory=set)

    def admit(self, citation: Citation) -> bool:
        if (citation.record_id in self._seen or len(self._seen) >= MAX_EXCERPTS
                or self.usage.excerpts_examined >= MAX_EXCERPTS):
            return False
        self._seen.add(citation.record_id)
        self.usage.excerpts_examined += 1
        byte_count = len(citation.evidence.encode("utf-8"))
        if byte_count > 600 or self.usage.evidence_bytes_examined + byte_count > MAX_BYTES:
            self.usage.oversized_excerpts += 1
            return False
        token_count = reference_tokens(citation.evidence)
        if token_count > 150 or self.usage.reference_tokens_examined + token_count > MAX_TOKENS:
            self.usage.oversized_excerpts += 1
            return False
        self.usage.reference_tokens_examined += token_count
        self.usage.evidence_bytes_examined += byte_count
        self._admitted.add(citation)
        return True

    def admitted(self, citation: Citation) -> bool:
        return citation in self._admitted


def reference_tokens(text: str) -> int:
    return len(REFERENCE_TOKEN.findall(text))


Outcome = Literal["skip", "evidence", "clarify", "abstain", "error"]


@dataclass
class RouteResult:
    snapshot_id: str
    outcome: Outcome
    reason: str
    stop_reason: str
    queries: tuple[SearchTrace, ...]
    facts: tuple[Fact, ...]
    missing_slots: tuple[str, ...]
    clarifying_question: str | None
    usage: Usage
    schema_version: int = 1

    @property
    def citations(self) -> tuple[Citation, ...]:
        return tuple(fact.citation for fact in self.facts)

    def to_dict(self) -> dict:
        result = asdict(self)
        result["citations"] = [asdict(citation) for citation in self.citations]
        return result
