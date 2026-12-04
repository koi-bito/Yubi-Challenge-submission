"""Deterministic Research/Signal Agent computing cross-asset momentum and volatility."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from assets.models import AssetUniverse


class MarketSignals(BaseModel):
    """Cross-sectional market signals computed strictly from history <= tick."""

    model_config = ConfigDict(frozen=True)

    tick: int
    date: str
    asset_momentum: dict[str, float]
    asset_volatility: dict[str, float]
    regime_risk_scale: float


def compute_market_signals(
    tick: int,
    date_str: str,
    visible_prices: pd.DataFrame,
    assets: AssetUniverse,
) -> MarketSignals:
    """Compute EWMA volatilities, dual-window momentum, and stress regime risk scaling."""
    momentum: dict[str, float] = {}
    volatility: dict[str, float] = {}
    equity_stress_ratios: list[float] = []

    returns_df = visible_prices.pct_change(fill_method=None).dropna(how="all")

    for ticker in assets.tickers():
        asset = assets.get(ticker)
        if ticker not in returns_df.columns:
            momentum[ticker] = 0.0
            volatility[ticker] = asset.base_volatility
            continue

        series = returns_df[ticker].dropna()
        if len(series) < 5:
            momentum[ticker] = 0.0
            volatility[ticker] = asset.base_volatility
            continue

        arr = series.to_numpy(dtype=np.float64)
        # EWMA annualized volatility (span=20)
        ewm_var = float(series.ewm(span=20, min_periods=5).var().iloc[-1])
        ann_vol = float(np.sqrt(max(ewm_var, 1e-8) * 252.0))
        ann_vol = max(0.005, min(1.50, ann_vol))
        volatility[ticker] = ann_vol

        # Fast vs slow moving return spread (15d vs 60d) scaled by volatility to curb whipsaw
        fast_window = min(15, len(arr))
        slow_window = min(60, len(arr))
        fast_ret = float(np.mean(arr[-fast_window:])) * 252.0
        slow_ret = float(np.mean(arr[-slow_window:])) * 252.0
        raw_z = (fast_ret - slow_ret) / max(ann_vol, 0.02)
        momentum[ticker] = float(math.tanh(raw_z))

        if asset.asset_class == "equity" and len(arr) >= 20:
            short_vol = float(np.std(arr[-10:]) * np.sqrt(252.0))
            long_vol = float(np.std(arr[-min(60, len(arr)) :]) * np.sqrt(252.0))
            if long_vol > 1e-6:
                equity_stress_ratios.append(short_vol / long_vol)

    # Risk-off regime damper when short-term equity vol spikes sharply vs baseline
    regime_scale = 1.0
    if equity_stress_ratios:
        max_stress = max(equity_stress_ratios)
        if max_stress > 1.35:
            # Smoothly scale down from 1.0 to 0.45 under severe crash volatility
            regime_scale = max(0.45, 1.0 - 0.45 * min(1.0, (max_stress - 1.35) / 1.2))

    return MarketSignals(
        tick=tick,
        date=date_str,
        asset_momentum=momentum,
        asset_volatility=volatility,
        regime_risk_scale=regime_scale,
    )
