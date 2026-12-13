"""The history the backtest lab runs on: the bundled one, loaded once and kept in memory."""

from __future__ import annotations

from backtestlab.market import MarketHistory
from backtestlab.storage import bundled_history

_history: MarketHistory | None = None


def current() -> MarketHistory:
    """The history every run uses. Loaded on first use, then reused."""
    global _history
    if _history is None:
        _history = bundled_history()
    return _history
