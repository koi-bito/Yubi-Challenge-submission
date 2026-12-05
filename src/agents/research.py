"""Deterministic Research/Signal Agent computing cross-asset momentum and volatility."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from assets.models import AssetUniverse


class MarketSignals(BaseModel):
    """Cross-sectional market signals computed strictly from history <= tick."""

    model_config = ConfigDict(frozen=True)

    tick: int
    date: str
    asset_momentum: dict[str, float]
    asset_volatility: dict[str, float]
    regime_risk_scale: float
    asset_cov: dict[str, dict[str, float]] = Field(default_factory=dict)


def _compute_ewma_cov_matrix(
    returns_df: pd.DataFrame,
    tickers: tuple[str, ...],
    volatility: dict[str, float],
    span: int = 20,
    shrinkage: float = 0.15,
) -> dict[str, dict[str, float]]:
    """Compute shrunk, PSD-projected annualized EWMA covariance strictly from <= tick returns."""
    n = len(tickers)
    vols = np.array([volatility[tk] for tk in tickers], dtype=np.float64)
    if n == 0:
        return {}

    corr = np.eye(n, dtype=np.float64)
    if len(returns_df) >= 5 and n >= 2:
        aligned = returns_df.reindex(columns=list(tickers)).to_numpy(dtype=np.float64)
        t_len = aligned.shape[0]
        alpha = 2.0 / (span + 1.0)
        # Most recent row gets highest weight (1.0), decaying by (1 - alpha) backwards
        exponents = np.arange(t_len - 1, -1, -1, dtype=np.float64)
        raw_w = (1.0 - alpha) ** exponents

        # Demean each column using EWMA finite observations
        finite = np.isfinite(aligned)
        col_counts = finite.sum(axis=0)
        demeaned = np.zeros_like(aligned)
        for j in range(n):
            mask = finite[:, j]
            if int(col_counts[j]) >= 5:
                w_j = raw_w[mask]
                w_sum = float(np.sum(w_j))
                if w_sum > 0.0:
                    mu_j = float(np.sum(w_j * aligned[mask, j]) / w_sum)
                    demeaned[mask, j] = aligned[mask, j] - mu_j

        # Pairwise EWMA correlation where both assets have >= 5 co-observations
        for i in range(n):
            if int(col_counts[i]) < 5:
                continue
            for j in range(i + 1, n):
                if int(col_counts[j]) < 5:
                    continue
                both = finite[:, i] & finite[:, j]
                if int(np.sum(both)) < 5:
                    continue
                w_b = raw_w[both]
                w_sum = float(np.sum(w_b))
                if w_sum <= 1e-15:
                    continue
                xi = demeaned[both, i]
                xj = demeaned[both, j]
                var_i = float(np.sum(w_b * xi * xi))
                var_j = float(np.sum(w_b * xj * xj))
                denom = math.sqrt(max(var_i * var_j, 0.0))
                if denom > 1e-15:
                    rho = float(np.sum(w_b * xi * xj)) / denom
                    rho = max(-0.98, min(0.98, rho))
                    corr[i, j] = rho
                    corr[j, i] = rho

        # Linear shrinkage toward diagonal + PSD eigenvalue floor
        corr = (1.0 - shrinkage) * corr + shrinkage * np.eye(n, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(corr)
        if float(np.min(eigvals)) < 1e-6:
            clipped = np.maximum(eigvals, 1e-6)
            corr = (eigvecs * clipped) @ eigvecs.T
            d_sqrt = np.sqrt(np.maximum(np.diag(corr), 1e-12))
            corr = corr / np.outer(d_sqrt, d_sqrt)
            np.fill_diagonal(corr, 1.0)

    cov = np.outer(vols, vols) * corr
    out: dict[str, dict[str, float]] = {}
    for i, tk_i in enumerate(tickers):
        row: dict[str, float] = {}
        for j, tk_j in enumerate(tickers):
            row[tk_j] = float(cov[i, j])
        out[tk_i] = row
    return out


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

    tickers = assets.tickers()
    asset_cov = _compute_ewma_cov_matrix(returns_df, tickers, volatility)

    return MarketSignals(
        tick=tick,
        date=date_str,
        asset_momentum=momentum,
        asset_volatility=volatility,
        regime_risk_scale=regime_scale,
        asset_cov=asset_cov,
    )
