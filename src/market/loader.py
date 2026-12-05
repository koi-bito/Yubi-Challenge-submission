"""Market data CSV loader supporting wide and tidy schemas with malformed-input handling."""

from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

import pandas as pd

from assets.models import AssetUniverse

PRICE_QUANTUM = Decimal("0.0001")


class MarketDataError(ValueError):
    """Raised when market data input cannot be parsed or lacks required structure."""


class MarketData:
    """Validated multi-asset price matrix with exact Decimal rows and float64 history."""

    def __init__(
        self,
        dates: tuple[str, ...],
        prices_df: pd.DataFrame,
        decimal_rows: tuple[dict[str, Decimal | None], ...],
        warnings: tuple[str, ...] = (),
    ) -> None:
        self.dates = dates
        self.prices_df = prices_df
        self.decimal_rows = decimal_rows
        self.warnings = warnings

    @property
    def total_rows(self) -> int:
        """Total number of trading dates available in the dataset."""
        return len(self.dates)

    @property
    def tickers(self) -> tuple[str, ...]:
        """Tickers present in the loaded market dataset."""
        return tuple(str(col) for col in self.prices_df.columns)


def _to_decimal_price(val: object) -> Decimal | None:
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    try:
        dec = Decimal(str(val)).quantize(PRICE_QUANTUM)
    except Exception:
        return None
    if dec <= Decimal("0"):
        return None
    return dec


def load_market_data(path: Path, assets: AssetUniverse | None = None) -> MarketData:
    """Load wide (`date,T1,T2,...`) or tidy (`date,ticker,close`) CSV safely."""
    if not path.exists():
        raise FileNotFoundError(f"Market data CSV not found: {path}")

    try:
        raw_df = pd.read_csv(path)
    except Exception as exc:
        raise MarketDataError(f"Failed to parse market CSV {path}: {exc}") from exc

    return market_data_from_dataframe(raw_df, assets=assets, source_label=str(path))


def market_data_from_dataframe(
    raw_df: pd.DataFrame,
    assets: AssetUniverse | None = None,
    source_label: str = "<dataframe>",
) -> MarketData:
    """Normalize wide (`date,T1,T2,...`) or tidy (`date,ticker,close`) DataFrame to MarketData."""
    if raw_df.empty:
        raise MarketDataError(f"Market data {source_label} is empty.")

    raw_df = raw_df.copy()
    lower_cols = {str(c).strip().lower(): c for c in raw_df.columns}
    if "date" not in lower_cols:
        raise MarketDataError(f"Market data {source_label} must contain a 'date' column.")

    date_col = lower_cols["date"]
    warnings: list[str] = []

    if {"ticker", "close"}.issubset(lower_cols.keys()) or {"ticker", "price"}.issubset(
        lower_cols.keys()
    ):
        ticker_col = lower_cols["ticker"]
        val_col = lower_cols["close"] if "close" in lower_cols else lower_cols["price"]
        raw_df[date_col] = pd.to_datetime(raw_df[date_col], errors="coerce")
        raw_df = raw_df.dropna(subset=[date_col])
        raw_df[ticker_col] = raw_df[ticker_col].astype(str).str.strip().str.upper()
        raw_df[val_col] = pd.to_numeric(raw_df[val_col], errors="coerce")
        pivot_df = raw_df.pivot_table(
            index=date_col, columns=ticker_col, values=val_col, aggfunc="last"
        )
        pivot_df = pivot_df.sort_index()
    else:
        raw_df[date_col] = pd.to_datetime(raw_df[date_col], errors="coerce")
        bad_dates = int(raw_df[date_col].isna().sum())
        if bad_dates > 0:
            warnings.append(f"Dropped {bad_dates} row(s) with unparseable dates.")
            raw_df = raw_df.dropna(subset=[date_col])
        if raw_df.empty:
            raise MarketDataError(f"Market data {source_label} has zero valid dates.")
        dup_count = int(raw_df.duplicated(subset=[date_col]).sum())
        if dup_count > 0:
            warnings.append(f"Deduplicated {dup_count} duplicate date row(s), keeping last.")
            raw_df = raw_df.drop_duplicates(subset=[date_col], keep="last")
        raw_df = raw_df.sort_values(by=date_col).set_index(date_col)
        raw_df.columns = [str(c).strip().upper() for c in raw_df.columns]
        for col in raw_df.columns:
            raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")
        pivot_df = raw_df

    if assets is not None:
        missing_tickers = [t for t in assets.tickers() if t not in pivot_df.columns]
        if missing_tickers:
            warnings.append(
                f"Asset universe tickers absent from market CSV (marked halted): {missing_tickers}"
            )
            for t in missing_tickers:
                pivot_df[t] = float("nan")
        # Keep universe columns in canonical order plus any extra columns ignored
        pivot_df = pivot_df[list(assets.tickers())]

    # Replace non-positive prices with NaN so signal math never sees 0 or negative prices
    for col in pivot_df.columns:
        non_pos = pivot_df[col] <= 0
        if bool(non_pos.any()):
            count = int(non_pos.sum())
            warnings.append(f"Ticker {col} had {count} non-positive price(s) treated as halted.")
            pivot_df.loc[non_pos, col] = float("nan")

    nan_cells = int(pivot_df.isna().sum().sum())
    if nan_cells > 0:
        warnings.append(f"Market data contains {nan_cells} missing/halted price cell(s).")

    dates = tuple(ts.strftime("%Y-%m-%d") for ts in pivot_df.index)
    decimal_rows_list: list[dict[str, Decimal | None]] = []
    cols = list(pivot_df.columns)
    for row_vals in pivot_df.itertuples(index=False, name=None):
        row_map: dict[str, Decimal | None] = {}
        for col_name, raw_val in zip(cols, row_vals, strict=True):
            row_map[str(col_name)] = _to_decimal_price(raw_val)
        decimal_rows_list.append(row_map)

    return MarketData(
        dates=dates,
        prices_df=pivot_df.astype("float64"),
        decimal_rows=tuple(decimal_rows_list),
        warnings=tuple(warnings),
    )
