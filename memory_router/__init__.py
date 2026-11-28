"""Local, bounded Markdown memory retrieval."""

from .corpus import build_index
from .router import MemoryRouter
from .store import EvidenceStore, SQLiteStore
from .types import Exchange, MemoryRouterError, RouteRequest, RouteResult

__all__ = [
    "EvidenceStore", "Exchange", "MemoryRouterError", "MemoryRouter", "RouteRequest",
    "RouteResult", "SQLiteStore", "build_index",
]
