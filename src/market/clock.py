"""Anti-lookahead SimulationClock stepping sequentially across market ticks."""

from __future__ import annotations

from decimal import Decimal

import pandas as pd

from market.loader import MarketData


class SimulationClock:
    """Time-stepped simulation clock exposing strictly past-and-current data only."""

    def __init__(self, market_data: MarketData, warmup_ticks: int = 60) -> None:
        if warmup_ticks < 0:
            raise ValueError(f"warmup_ticks must be >= 0, got {warmup_ticks}")
        if market_data.total_rows <= warmup_ticks:
            raise ValueError(
                f"Market data has {market_data.total_rows} rows, insufficient for "
                f"warmup_ticks={warmup_ticks}."
            )
        self._market = market_data
        self._warmup_ticks = warmup_ticks
        self._num_ticks = market_data.total_rows - warmup_ticks

    @property
    def num_ticks(self) -> int:
        """Total number of active simulation ticks after warmup."""
        return self._num_ticks

    @property
    def warmup_ticks(self) -> int:
        """Number of leading warm-up rows excluded from active simulation ticks."""
        return self._warmup_ticks

    def date_for_tick(self, tick: int) -> str:
        """Return ISO date string for active simulation tick."""
        abs_idx = self._resolve_abs_index(tick)
        return self._market.dates[abs_idx]

    def current_prices(self, tick: int) -> dict[str, Decimal | None]:
        """Return exact Decimal prices (or None if halted) at tick t only."""
        abs_idx = self._resolve_abs_index(tick)
        return dict(self._market.decimal_rows[abs_idx])

    def visible_history(self, tick: int, max_window: int = 120) -> pd.DataFrame:
        """Return float64 price slice strictly <= tick t (anti-lookahead guarantee)."""
        abs_idx = self._resolve_abs_index(tick)
        start_idx = max(0, abs_idx + 1 - max_window)
        return self._market.prices_df.iloc[start_idx : abs_idx + 1].copy()

    def _resolve_abs_index(self, tick: int) -> int:
        if tick < 0 or tick >= self._num_ticks:
            raise IndexError(f"Tick {tick} out of bounds [0, {self._num_ticks - 1}].")
        return self._warmup_ticks + tick
