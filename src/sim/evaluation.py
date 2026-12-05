"""Paired-seed evaluation harness (CRN), dev/holdout split, and signal IC diagnostics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from agents.optimizer import OptimizerConfig
from agents.research import compute_market_signals
from assets.models import AssetUniverse
from clients.models import ZERO, ClientProfile
from compliance.models import RuleSet
from market.clock import SimulationClock
from market.generator import ScenarioRegime, generate_synthetic_market
from market.loader import market_data_from_dataframe
from sim.metrics import PortfolioPerformanceStats, compute_baseline_curves, compute_nav_stats
from sim.runner import run_simulation

DEV_SEEDS: tuple[int, ...] = tuple(range(1, 31))
HOLDOUT_SEEDS: tuple[int, ...] = tuple(range(1000, 1030))
_HOLDOUT_SET: frozenset[int] = frozenset(HOLDOUT_SEEDS)


def assert_seeds_allowed(seeds: Sequence[int], *, allow_holdout: bool = False) -> None:
    """Prevent accidental evaluation on held-out seeds before configuration freeze."""
    if allow_holdout:
        return
    overlap = sorted(set(seeds) & _HOLDOUT_SET)
    if overlap:
        raise ValueError(
            f"Refusing to evaluate held-out seeds {overlap} while allow_holdout=False. "
            "Use DEV_SEEDS (1..30) until Phase 7 configuration freeze."
        )


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for incomplete beta function I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value using regularized incomplete beta."""
    if df <= 0 or not math.isfinite(t_stat):
        return 1.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return float(min(1.0, max(0.0, _betainc(0.5 * df, 0.5, x))))


def student_t_crit_95(df: int) -> float:
    """Exact 97.5th percentile two-sided 95% Student-t critical value via bisection."""
    if df <= 0:
        return 1.96
    lo, hi = 0.0, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_pvalue(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class SampleSummary(BaseModel):
    """Cross-seed statistical summary with Student-t 95% confidence interval."""

    model_config = ConfigDict(frozen=True)

    n: int
    mean: float
    std: float
    se: float
    t_stat: float
    p_value: float
    ci_95_low: float
    ci_95_high: float
    contains_zero: bool


def summarize_sample(values: Sequence[float]) -> SampleSummary:
    """Summarize i.i.d. per-seed values with mean, std, t-stat, p-value, and 95% CI."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return SampleSummary(
            n=0,
            mean=0.0,
            std=0.0,
            se=0.0,
            t_stat=0.0,
            p_value=1.0,
            ci_95_low=0.0,
            ci_95_high=0.0,
            contains_zero=True,
        )
    mean = float(np.mean(arr))
    if n == 1:
        return SampleSummary(
            n=1,
            mean=mean,
            std=0.0,
            se=0.0,
            t_stat=0.0,
            p_value=1.0,
            ci_95_low=mean,
            ci_95_high=mean,
            contains_zero=mean == 0.0,
        )
    std = float(np.std(arr, ddof=1))
    se = std / math.sqrt(n)
    if se <= 1e-15:
        t_stat = 0.0 if abs(mean) <= 1e-15 else math.copysign(1e6, mean)
        p_val = 1.0 if abs(mean) <= 1e-15 else 0.0
        half = 0.0
    else:
        t_stat = mean / se
        p_val = student_t_two_sided_pvalue(t_stat, n - 1)
        half = student_t_crit_95(n - 1) * se
    lo = mean - half
    hi = mean + half
    return SampleSummary(
        n=n,
        mean=mean,
        std=std,
        se=se,
        t_stat=t_stat,
        p_value=p_val,
        ci_95_low=lo,
        ci_95_high=hi,
        contains_zero=(lo <= 0.0 <= hi),
    )


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Compute average-tie ranks in O(n log n) using pandas."""
    return pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Finite-sample Pearson correlation returning NaN if degenerate."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return float("nan")
    xv = x[mask] - float(np.mean(x[mask]))
    yv = y[mask] - float(np.mean(y[mask]))
    denom = float(np.sqrt(np.sum(xv * xv) * np.sum(yv * yv)))
    if denom <= 1e-15:
        return float("nan")
    return float(np.sum(xv * yv) / denom)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Finite-sample Spearman rank correlation returning NaN if degenerate."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return float("nan")
    return _pearson(_rankdata(x[mask]), _rankdata(y[mask]))


def _bootstrap_ci(
    values: Sequence[float], n_boot: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI over independent per-seed values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        val = float(arr[0]) if len(arr) == 1 else 0.0
        return (val, val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


class ICBucketReport(BaseModel):
    """Cross-seed IC summary for a specific signal, horizon, and universe slice."""

    model_config = ConfigDict(frozen=True)

    label: str
    horizon_days: int
    metric: str
    summary: SampleSummary
    bootstrap_95_low: float
    bootstrap_95_high: float
    per_seed_means: tuple[float, ...]


class ICDiagnosticReport(BaseModel):
    """Complete Phase 1 signal IC and volatility-forecastability diagnostic."""

    model_config = ConfigDict(frozen=True)

    seeds: tuple[int, ...]
    regime: str
    cross_sectional: tuple[ICBucketReport, ...]
    per_asset_momentum: tuple[ICBucketReport, ...]
    volatility_forecast: tuple[ICBucketReport, ...]


def _single_seed_ic(
    seed: int,
    assets: AssetUniverse,
    horizons: tuple[int, ...],
    regime: ScenarioRegime,
) -> dict[str, dict[str, float]]:
    """Compute per-seed mean IC metrics for momentum and EWMA volatility."""
    df = generate_synthetic_market(
        assets=assets,
        n_days=564,
        seed=seed,
        regime=regime,
        start_date=date(2024, 1, 2),
    )
    market = market_data_from_dataframe(df, assets=assets)
    clock = SimulationClock(market, warmup_ticks=60)

    tickers = list(assets.tickers())
    non_cash_idx = [i for i, tk in enumerate(tickers) if not assets.get(tk).is_cash_equivalent]
    n_ticks = clock.num_ticks
    n_assets = len(tickers)

    mom_mat = np.zeros((n_ticks, n_assets), dtype=np.float64)
    vol_mat = np.zeros((n_ticks, n_assets), dtype=np.float64)

    for tick in range(n_ticks):
        sig = compute_market_signals(
            tick=tick,
            date_str=clock.date_for_tick(tick),
            visible_prices=clock.visible_history(tick, max_window=120),
            assets=assets,
        )
        for j, tk in enumerate(tickers):
            mom_mat[tick, j] = sig.asset_momentum[tk]
            vol_mat[tick, j] = sig.asset_volatility[tk]

    px_active = market.prices_df.iloc[60 : 60 + n_ticks][tickers].to_numpy(dtype=np.float64)
    daily_rets = np.diff(px_active, axis=0) / px_active[:-1]  # shape (n_ticks - 1, n_assets)

    out: dict[str, dict[str, float]] = {"xs": {}, "asset": {}, "vol": {}}

    for h in horizons:
        fwd_ret = px_active[h:] / px_active[:-h] - 1.0  # ticks 0 .. n_ticks - h - 1
        mom_slice = mom_mat[: n_ticks - h]

        xs_p_all: list[float] = []
        xs_s_all: list[float] = []
        xs_p_nc: list[float] = []
        xs_s_nc: list[float] = []
        for t in range(len(fwd_ret)):
            xs_p_all.append(_pearson(mom_slice[t], fwd_ret[t]))
            xs_s_all.append(_spearman(mom_slice[t], fwd_ret[t]))
            xs_p_nc.append(_pearson(mom_slice[t, non_cash_idx], fwd_ret[t, non_cash_idx]))
            xs_s_nc.append(_spearman(mom_slice[t, non_cash_idx], fwd_ret[t, non_cash_idx]))

        out["xs"][f"all_pearson_h{h}"] = float(np.nanmean(xs_p_all))
        out["xs"][f"all_spearman_h{h}"] = float(np.nanmean(xs_s_all))
        out["xs"][f"noncash_pearson_h{h}"] = float(np.nanmean(xs_p_nc))
        out["xs"][f"noncash_spearman_h{h}"] = float(np.nanmean(xs_s_nc))

        for j, tk in enumerate(tickers):
            out["asset"][f"{tk}_pearson_h{h}"] = _pearson(mom_slice[:, j], fwd_ret[:, j])
            out["asset"][f"{tk}_spearman_h{h}"] = _spearman(mom_slice[:, j], fwd_ret[:, j])

    # Volatility forecastability: EWMA vol at tick t vs forward realized vol over t+1..t+h
    for h in (5, 20):
        # daily_rets[t] corresponds to return from tick t -> t+1
        fwd_rv = np.zeros((n_ticks - h, n_assets), dtype=np.float64)
        for t in range(n_ticks - h):
            window = daily_rets[t : t + h]
            fwd_rv[t] = np.sqrt(252.0 * np.mean(window * window, axis=0))
        vol_slice = vol_mat[: n_ticks - h]

        xs_v_s: list[float] = []
        ts_v_p: list[float] = []
        for t in range(len(fwd_rv)):
            xs_v_s.append(_spearman(vol_slice[t, non_cash_idx], fwd_rv[t, non_cash_idx]))
        for j in non_cash_idx:
            ts_v_p.append(_pearson(vol_slice[:, j], fwd_rv[:, j]))
        out["vol"][f"noncash_xs_spearman_h{h}"] = float(np.nanmean(xs_v_s))
        out["vol"][f"noncash_ts_pearson_h{h}"] = float(np.nanmean(ts_v_p))

    # Next-day absolute return vs forecast daily vol
    abs_next = np.abs(daily_rets)
    vol_1 = vol_mat[:-1]
    ts_abs_p = [_pearson(vol_1[:, j], abs_next[:, j]) for j in non_cash_idx]
    out["vol"]["noncash_ts_pearson_abs1d"] = float(np.nanmean(ts_abs_p))
    return out


def compute_ic_diagnostic(
    assets: AssetUniverse,
    seeds: Sequence[int] = DEV_SEEDS,
    horizons: tuple[int, ...] = (1, 5, 20),
    regime: ScenarioRegime = "normal",
    allow_holdout: bool = False,
) -> ICDiagnosticReport:
    """Measure momentum IC and EWMA volatility forecastability across independent seeds."""
    assert_seeds_allowed(seeds, allow_holdout=allow_holdout)
    seed_tuple = tuple(seeds)
    per_seed = [_single_seed_ic(s, assets, horizons, regime) for s in seed_tuple]

    def _bucket(label: str, h: int, metric: str, vals: list[float]) -> ICBucketReport:
        lo, hi = _bootstrap_ci(vals, n_boot=5000, seed=42)
        return ICBucketReport(
            label=label,
            horizon_days=h,
            metric=metric,
            summary=summarize_sample(vals),
            bootstrap_95_low=lo,
            bootstrap_95_high=hi,
            per_seed_means=tuple(vals),
        )

    xs_reports: list[ICBucketReport] = []
    for h in horizons:
        for universe_lbl in ("all", "noncash"):
            for corr_kind in ("pearson", "spearman"):
                key = f"{universe_lbl}_{corr_kind}_h{h}"
                vals = [r["xs"][key] for r in per_seed]
                xs_reports.append(_bucket(universe_lbl, h, corr_kind, vals))

    asset_reports: list[ICBucketReport] = []
    for tk in assets.tickers():
        for h in horizons:
            for corr_kind in ("pearson", "spearman"):
                key = f"{tk}_{corr_kind}_h{h}"
                vals = [r["asset"][key] for r in per_seed]
                asset_reports.append(_bucket(tk, h, corr_kind, vals))

    vol_reports: list[ICBucketReport] = [
        _bucket(
            "noncash_ts_abs_ret",
            1,
            "pearson",
            [r["vol"]["noncash_ts_pearson_abs1d"] for r in per_seed],
        ),
        _bucket(
            "noncash_ts_realized_vol",
            5,
            "pearson",
            [r["vol"]["noncash_ts_pearson_h5"] for r in per_seed],
        ),
        _bucket(
            "noncash_xs_realized_vol",
            5,
            "spearman",
            [r["vol"]["noncash_xs_spearman_h5"] for r in per_seed],
        ),
        _bucket(
            "noncash_ts_realized_vol",
            20,
            "pearson",
            [r["vol"]["noncash_ts_pearson_h20"] for r in per_seed],
        ),
        _bucket(
            "noncash_xs_realized_vol",
            20,
            "spearman",
            [r["vol"]["noncash_xs_spearman_h20"] for r in per_seed],
        ),
    ]

    return ICDiagnosticReport(
        seeds=seed_tuple,
        regime=regime,
        cross_sectional=tuple(xs_reports),
        per_asset_momentum=tuple(asset_reports),
        volatility_forecast=tuple(vol_reports),
    )


class SeedEvaluationRecord(BaseModel):
    """Paired common-random-number evaluation record for a single market seed."""

    model_config = ConfigDict(frozen=True)

    seed: int
    regime: str
    system_stats: PortfolioPerformanceStats
    suitability_baseline: PortfolioPerformanceStats
    equal_weight_baseline: PortfolioPerformanceStats
    agg_system_stats: PortfolioPerformanceStats
    agg_suitability_stats: PortfolioPerformanceStats
    agg_equal_weight_stats: PortfolioPerformanceStats
    agg_system_nav: tuple[float, ...]
    agg_suitability_nav: tuple[float, ...]
    agg_equal_weight_nav: tuple[float, ...]
    band_sharpe_diffs: dict[str, float]
    band_return_diffs: dict[str, float]
    delta_sharpe: float
    delta_agg_sharpe: float
    delta_return: float
    delta_maxdd: float
    fee_drag_2yr_pct: float
    fee_drag_ann_pct: float
    tick0_transition_fee_pct: float
    compliance_veto_rate: float
    remediation_events: int
    active_breach_count: int
    unresolved_breach_count: int
    double_fill_count: int
    max_conservation_error: Decimal
    fail_closed_events: int
    max_projection_residual: float


def _evaluate_single_seed_worker(
    args: tuple[
        int,
        AssetUniverse,
        tuple[ClientProfile, ...],
        RuleSet,
        ScenarioRegime,
        float,
        OptimizerConfig | None,
    ],
) -> SeedEvaluationRecord:
    """Execute one full 50-client x 504-tick simulation + paired baselines for one seed."""
    seed, assets, clients, rules, regime, risk_free_annual, optimizer_config = args
    df = generate_synthetic_market(
        assets=assets,
        n_days=564,
        seed=seed,
        regime=regime,
        start_date=date(2024, 1, 2),
    )
    market = market_data_from_dataframe(df, assets=assets)
    clock = SimulationClock(market, warmup_ticks=60)

    res = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id=f"eval-s{seed}",
        workers=1,
        checkpoint_every=0,
        output_dir=None,
        optimizer_config=optimizer_config,
    )
    s = res.summary

    sys_curves = [[float(x) for x in res.nav_history[c.client_id]] for c in clients]
    eq_curves, suit_curves = compute_baseline_curves(clock, clients, assets, rules)

    agg_sys_nav = tuple(
        float(sum(sys_curves[c_idx][t] for c_idx in range(len(clients))))
        for t in range(clock.num_ticks)
    )
    agg_suit_nav = tuple(
        float(sum(suit_curves[c_idx][t] for c_idx in range(len(clients))))
        for t in range(clock.num_ticks)
    )
    agg_eq_nav = tuple(
        float(sum(eq_curves[c_idx][t] for c_idx in range(len(clients))))
        for t in range(clock.num_ticks)
    )

    agg_sys_stats = compute_nav_stats([list(agg_sys_nav)], risk_free_annual=risk_free_annual)
    agg_suit_stats = compute_nav_stats([list(agg_suit_nav)], risk_free_annual=risk_free_annual)
    agg_eq_stats = compute_nav_stats([list(agg_eq_nav)], risk_free_annual=risk_free_annual)

    # Risk-band paired comparisons
    band_sharpe_diffs: dict[str, float] = {}
    band_return_diffs: dict[str, float] = {}
    bands = sorted({c.risk_band for c in clients})
    for b in bands:
        b_sys = [sys_curves[i] for i, c in enumerate(clients) if c.risk_band == b]
        b_suit = [suit_curves[i] for i, c in enumerate(clients) if c.risk_band == b]
        st_sys = compute_nav_stats(b_sys, risk_free_annual=risk_free_annual)
        st_suit = compute_nav_stats(b_suit, risk_free_annual=risk_free_annual)
        band_sharpe_diffs[b] = st_sys.sharpe_ratio - st_suit.sharpe_ratio
        band_return_diffs[b] = st_sys.annualized_return - st_suit.annualized_return

    init_cap_total = sum(float(st.initial_capital) for st in res.final_states.values())
    tick0_drop = max(0.0, init_cap_total - agg_sys_nav[0]) if agg_sys_nav else 0.0
    tick0_fee_pct = (tick0_drop / init_cap_total) * 100.0 if init_cap_total > 0 else 0.0

    return SeedEvaluationRecord(
        seed=seed,
        regime=regime,
        system_stats=s.system_stats,
        suitability_baseline=s.suitability_baseline,
        equal_weight_baseline=s.equal_weight_baseline,
        agg_system_stats=agg_sys_stats,
        agg_suitability_stats=agg_suit_stats,
        agg_equal_weight_stats=agg_eq_stats,
        agg_system_nav=agg_sys_nav,
        agg_suitability_nav=agg_suit_nav,
        agg_equal_weight_nav=agg_eq_nav,
        band_sharpe_diffs=band_sharpe_diffs,
        band_return_diffs=band_return_diffs,
        delta_sharpe=s.system_stats.sharpe_ratio - s.suitability_baseline.sharpe_ratio,
        delta_agg_sharpe=agg_sys_stats.sharpe_ratio - agg_suit_stats.sharpe_ratio,
        delta_return=s.system_stats.annualized_return - s.suitability_baseline.annualized_return,
        delta_maxdd=s.system_stats.max_drawdown - s.suitability_baseline.max_drawdown,
        fee_drag_2yr_pct=s.turnover_fee_drag_pct,
        fee_drag_ann_pct=s.turnover_fee_drag_pct / 2.0,
        tick0_transition_fee_pct=tick0_fee_pct,
        compliance_veto_rate=s.compliance_veto_rate,
        remediation_events=s.remediation_events,
        active_breach_count=s.active_breach_count,
        unresolved_breach_count=s.unresolved_breach_count,
        double_fill_count=s.double_fill_count,
        max_conservation_error=s.max_conservation_error,
        fail_closed_events=s.fail_closed_events,
        max_projection_residual=s.max_projection_residual,
    )


class PairedSuiteSummary(BaseModel):
    """Aggregated paired-CRN comparison across a seed split."""

    model_config = ConfigDict(frozen=True)

    seeds: tuple[int, ...]
    regime: str
    system_return: SampleSummary
    suitability_return: SampleSummary
    delta_return: SampleSummary
    system_sharpe: SampleSummary
    suitability_sharpe: SampleSummary
    delta_sharpe: SampleSummary
    agg_system_sharpe: SampleSummary
    agg_suitability_sharpe: SampleSummary
    delta_agg_sharpe: SampleSummary
    system_maxdd: SampleSummary
    suitability_maxdd: SampleSummary
    delta_maxdd: SampleSummary
    fee_drag_2yr_pct: SampleSummary
    fee_drag_ann_pct: SampleSummary
    tick0_transition_fee_pct: SampleSummary
    veto_rate: SampleSummary
    remediation_events: SampleSummary
    band_delta_sharpe: dict[str, SampleSummary]
    band_delta_return: dict[str, SampleSummary]
    all_invariants_zero: bool
    total_active_breaches: int
    total_unresolved_breaches: int
    total_double_fills: int
    max_conservation_error: Decimal


def summarize_paired_suite(records: Sequence[SeedEvaluationRecord]) -> PairedSuiteSummary:
    """Compute cross-seed paired statistics from common-random-number seed runs."""
    if not records:
        raise ValueError("Cannot summarize empty seed evaluation list.")

    bands = sorted(records[0].band_sharpe_diffs.keys())
    band_ds = {b: summarize_sample([r.band_sharpe_diffs[b] for r in records]) for b in bands}
    band_dr = {b: summarize_sample([r.band_return_diffs[b] for r in records]) for b in bands}

    tot_active = sum(r.active_breach_count for r in records)
    tot_unres = sum(r.unresolved_breach_count for r in records)
    tot_double = sum(r.double_fill_count for r in records)
    max_cons = max((r.max_conservation_error for r in records), default=ZERO)

    return PairedSuiteSummary(
        seeds=tuple(r.seed for r in records),
        regime=records[0].regime,
        system_return=summarize_sample([r.system_stats.annualized_return for r in records]),
        suitability_return=summarize_sample(
            [r.suitability_baseline.annualized_return for r in records]
        ),
        delta_return=summarize_sample([r.delta_return for r in records]),
        system_sharpe=summarize_sample([r.system_stats.sharpe_ratio for r in records]),
        suitability_sharpe=summarize_sample([r.suitability_baseline.sharpe_ratio for r in records]),
        delta_sharpe=summarize_sample([r.delta_sharpe for r in records]),
        agg_system_sharpe=summarize_sample([r.agg_system_stats.sharpe_ratio for r in records]),
        agg_suitability_sharpe=summarize_sample(
            [r.agg_suitability_stats.sharpe_ratio for r in records]
        ),
        delta_agg_sharpe=summarize_sample([r.delta_agg_sharpe for r in records]),
        system_maxdd=summarize_sample([r.system_stats.max_drawdown for r in records]),
        suitability_maxdd=summarize_sample([r.suitability_baseline.max_drawdown for r in records]),
        delta_maxdd=summarize_sample([r.delta_maxdd for r in records]),
        fee_drag_2yr_pct=summarize_sample([r.fee_drag_2yr_pct for r in records]),
        fee_drag_ann_pct=summarize_sample([r.fee_drag_ann_pct for r in records]),
        tick0_transition_fee_pct=summarize_sample([r.tick0_transition_fee_pct for r in records]),
        veto_rate=summarize_sample([r.compliance_veto_rate for r in records]),
        remediation_events=summarize_sample([float(r.remediation_events) for r in records]),
        band_delta_sharpe=band_ds,
        band_delta_return=band_dr,
        all_invariants_zero=(
            tot_active == 0 and tot_unres == 0 and tot_double == 0 and max_cons == ZERO
        ),
        total_active_breaches=tot_active,
        total_unresolved_breaches=tot_unres,
        total_double_fills=tot_double,
        max_conservation_error=max_cons,
    )


def run_paired_seed_suite(
    assets: AssetUniverse,
    clients: tuple[ClientProfile, ...],
    rules: RuleSet,
    seeds: Sequence[int] = DEV_SEEDS,
    regime: ScenarioRegime = "normal",
    max_workers: int = 8,
    risk_free_annual: float = 0.044,
    allow_holdout: bool = False,
    optimizer_config: OptimizerConfig | None = None,
) -> tuple[list[SeedEvaluationRecord], PairedSuiteSummary]:
    """Run paired CRN evaluations across `seeds` in parallel and aggregate stats."""
    assert_seeds_allowed(seeds, allow_holdout=allow_holdout)
    tasks = [
        (int(s), assets, clients, rules, regime, risk_free_annual, optimizer_config) for s in seeds
    ]

    records: list[SeedEvaluationRecord]
    if max_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            records = list(pool.map(_evaluate_single_seed_worker, tasks))
    else:
        records = [_evaluate_single_seed_worker(t) for t in tasks]

    records.sort(key=lambda r: r.seed)
    return (records, summarize_paired_suite(records))


def paired_report_to_dict(
    records: Sequence[SeedEvaluationRecord],
    summary: PairedSuiteSummary,
) -> dict[str, Any]:
    """Serialize paired suite summary and per-seed records cleanly for JSON output."""
    return {
        "summary": summary.model_dump(mode="json"),
        "per_seed": [r.model_dump(mode="json") for r in records],
    }
