"""Importable shadow-mode example for a host with its own trusted visibility scope."""

from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Mapping

from memory_router import EvidenceStore, Exchange, MemoryRouter, RouteRequest, SQLiteStore


def prepare_shadow(
    *,
    enabled: bool,
    trusted_mode: str,
    store_for_mode: Callable[[str], EvidenceStore],
    prompt: str,
    completed: Iterable[tuple[str, str]],
    as_of: date,
) -> dict | None:
    """Call after loading completed exchanges, then record these fields once per turn."""
    if not enabled:
        return None
    if trusted_mode not in {"public", "private"}:
        raise ValueError("The host must supply an authorized mode.")
    history = tuple(Exchange(user, answer) for user, answer in completed)
    store = store_for_mode(trusted_mode)
    result = MemoryRouter(store).route(RouteRequest(prompt, as_of, history))
    # The caller can persist this trace with its existing authorized execution journal.
    return {"schema_version": result.schema_version, "snapshot_id": result.snapshot_id,
            "as_of": as_of.isoformat(), "outcome": result.outcome, "reason": result.reason,
            "stop_reason": result.stop_reason, "rounds": result.usage.rounds,
            "evidence_tokens": result.usage.reference_tokens_emitted}


def bind_scopes(authorized_indexes: Mapping[str, Path]) -> Callable[[str], SQLiteStore]:
    """Build the factory from host config. Never take these paths from a prompt or tool."""
    indexes = dict(authorized_indexes)

    def build(mode: str) -> SQLiteStore:
        return SQLiteStore(indexes[mode])

    return build
