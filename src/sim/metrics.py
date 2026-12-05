"""Financial performance, latency percentile, and suitability-adjusted baseline metrics."""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
from pydantic import BaseModel, ConfigDict

from agents.optimizer import OptimizerConfig, _eligible_assets, _project_target_weights
from assets.models import AssetUniverse
from clients.models import ZERO, ClientProfile
from compliance.models import RuleSet
from market.clock import SimulationClock


class PortfolioPerformanceStats(BaseModel):
    """Aggregate risk-adjusted performance summary across client portfolios."""

    model_config = ConfigDict(frozen=True)

    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float


class BenchmarkSummary(BaseModel):
    """Combined financial, compliance, and runtime benchmark metrics for a simulation run."""

    model_config = ConfigDict(frozen=True)

    system_stats: PortfolioPerformanceStats
    equal_weight_baseline: PortfolioPerformanceStats
    suitability_baseline: PortfolioPerformanceStats
    total_clients: int
    total_ticks: int
    wall_time_sec: float
    throughput_client_ticks_per_sec: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    total_proposals: int
    blocked_proposals: int
    compliance_veto_rate: float
    remediation_events: int
    turnover_fee_drag_pct: float
    active_breach_count: int
    unresolved_breach_count: int
    double_fill_count: int
    max_conservation_error: Decimal
    fail_closed_events: int
    max_projection_residual: float = 0.0


def compute_nav_stats(
    nav_series_list: list[list[float]], risk_free_annual: float = 0.044
) -> PortfolioPerformanceStats:
    """Compute average per-client risk-adjusted return metrics from daily NAV curves."""
    rf_daily = risk_free_annual / 252.0
    ann_rets: list[float] = []
    ann_vols: list[float] = []
    sharpes: list[float] = []
    sortinos: list[float] = []
    max_dds: list[float] = []
    calmars: list[float] = []

    for series in nav_series_list:
        arr = np.asarray(series, dtype=np.float64)
        if len(arr) < 2 or arr[0] <= 0:
            continue
        rets = np.diff(arr) / arr[:-1]
        n = len(rets)
        total_factor = arr[-1] / arr[0]
        ann_ret = float(total_factor ** (252.0 / n) - 1.0)
        vol = float(np.std(rets, ddof=1) * math.sqrt(252.0)) if n > 1 else 0.0

        excess = rets - rf_daily
        mean_ex = float(np.mean(excess))
        std_ex = float(np.std(excess, ddof=1)) if n > 1 else 0.0
        sharpe = (mean_ex / std_ex) * math.sqrt(252.0) if std_ex > 1e-12 else 0.0

        downside = np.minimum(0.0, excess)
        downside_dev = float(np.sqrt(np.mean(downside**2)))
        sortino = (mean_ex / downside_dev) * math.sqrt(252.0) if downside_dev > 1e-12 else 0.0

        cummax = np.maximum.accumulate(arr)
        dds = (arr - cummax) / cummax
        max_dd = float(np.min(dds))
        calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

        ann_rets.append(ann_ret)
        ann_vols.append(vol)
        sharpes.append(sharpe)
        sortinos.append(sortino)
        max_dds.append(max_dd)
        calmars.append(calmar)

    if not ann_rets:
        return PortfolioPerformanceStats(
            annualized_return=0.0,
            annualized_volatility=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            calmar_ratio=0.0,
        )

    return PortfolioPerformanceStats(
        annualized_return=float(np.mean(ann_rets)),
        annualized_volatility=float(np.mean(ann_vols)),
        sharpe_ratio=float(np.mean(sharpes)),
        sortino_ratio=float(np.mean(sortinos)),
        max_drawdown=float(np.mean(max_dds)),
        calmar_ratio=float(np.mean(calmars)),
    )


def compute_baseline_curves(
    clock: SimulationClock,
    clients: tuple[ClientProfile, ...],
    assets: AssetUniverse,
    rules: RuleSet,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute per-client NAV curves for (equal_weight_bh, suitability_adjusted_static_bh)."""
    num_ticks = clock.num_ticks
    tickers = list(assets.tickers())
    # Build price matrix [num_ticks, num_assets] using forward-fill for halted prices
    price_rows: list[list[float]] = []
    prev_px: dict[str, float] = {}
    for t in range(num_ticks):
        raw = clock.current_prices(t)
        row: list[float] = []
        for tk in tickers:
            val = raw.get(tk)
            if val is not None and val > ZERO:
                fval = float(val)
                prev_px[tk] = fval
                row.append(fval)
            else:
                row.append(prev_px.get(tk, 100.0))
        price_rows.append(row)

    px_mat = np.asarray(price_rows, dtype=np.float64)
    rel_px = px_mat / px_mat[0:1, :]  # Normalized growth factor from tick 0

    # 1. Trivial equal-weight buy-and-hold (ignoring suitability constraints)
    eq_w = np.full(len(tickers), 1.0 / len(tickers), dtype=np.float64)
    eq_curve = rel_px @ eq_w

    eq_curves: list[list[float]] = []
    suit_curves: list[list[float]] = []

    tick0_raw = clock.current_prices(0)
    zero_mom = {t: 0.0 for t in tickers}
    prior_vol = {t: assets.get(t).base_volatility for t in tickers}
    from compliance.schemas import RemediationConstraints

    empty_rem = RemediationConstraints()
    static_cfg = OptimizerConfig(strategy_mode="legacy_momentum", target_vol_mult=None)

    for client in clients:
        init_val = float(client.initial_cash) + sum(
            float(q) * float(tick0_raw[t] or Decimal("100"))
            for t, q in client.initial_holdings.items()
        )
        eq_curves.append((eq_curve * init_val).tolist())

        band = rules.get_band(client.risk_band)
        eligible = _eligible_assets(client, band, assets, tick0_raw, empty_rem)
        w_map, cash_w, _ = _project_target_weights(
            client=client,
            band=band,
            eligible=eligible,
            signals_mom=zero_mom,
            signals_vol=prior_vol,
            regime_scale=1.0,
            buf=rules.remediation_buffer,
            config=static_cfg,
        )
        w_vec = np.array([float(w_map.get(tk, ZERO)) for tk in tickers], dtype=np.float64)
        cash_frac = max(0.0, 1.0 - float(np.sum(w_vec)))
        _ = cash_w
        suit_curve = (rel_px @ w_vec) + cash_frac
        suit_curves.append((suit_curve * init_val).tolist())

    return (eq_curves, suit_curves)


def compute_baselines(
    clock: SimulationClock,
    clients: tuple[ClientProfile, ...],
    assets: AssetUniverse,
    rules: RuleSet,
) -> tuple[PortfolioPerformanceStats, PortfolioPerformanceStats]:
    """Compute (equal_weight_buy_hold, suitability_adjusted_static_buy_hold) across clock ticks."""
    eq_curves, suit_curves = compute_baseline_curves(clock, clients, assets, rules)
    return (compute_nav_stats(eq_curves), compute_nav_stats(suit_curves))
