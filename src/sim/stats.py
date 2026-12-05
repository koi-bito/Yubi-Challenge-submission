"""Statistical protocol: JK-Memmel, Ledoit-Wolf, Stationary Bootstrap, DSR, and Null DGPs."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from market.loader import PRICE_QUANTUM

EULER_MASCHERONI = 0.5772156649015329


def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_ppf(p: float) -> float:
    """High-precision Acklam inverse standard normal CDF for 0 < p < 1."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must be strictly in (0, 1), got {p}")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return num / den
    if p <= p_high:
        q = p - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
    den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    return -(num / den)


def nav_to_returns(nav_series: Sequence[float]) -> np.ndarray:
    """Convert daily NAV curve to simple daily returns."""
    arr = np.asarray(nav_series, dtype=np.float64)
    if len(arr) < 2:
        return np.array([], dtype=np.float64)
    return np.diff(arr) / arr[:-1]


class SharpeDiffTestResult(BaseModel):
    """Result of paired Sharpe difference hypothesis test (JK-Memmel / Ledoit-Wolf)."""

    model_config = ConfigDict(frozen=True)

    method: str
    n_obs: int
    sharpe_sys_ann: float
    sharpe_bh_ann: float
    delta_sharpe_ann: float
    se_delta_ann: float
    stat: float
    p_value: float


def jobson_korkie_memmel(
    sys_returns: np.ndarray,
    bh_returns: np.ndarray,
    risk_free_annual: float = 0.044,
) -> SharpeDiffTestResult:
    """Jobson-Korkie (1981) Sharpe difference test with Memmel (2003) exact correction."""
    if len(sys_returns) != len(bh_returns) or len(sys_returns) < 3:
        raise ValueError("Return series must match in length and contain >= 3 observations.")
    rf_daily = risk_free_annual / 252.0
    ex1 = sys_returns - rf_daily
    ex2 = bh_returns - rf_daily
    n = len(ex1)

    mu1 = float(np.mean(ex1))
    mu2 = float(np.mean(ex2))
    s1 = float(np.std(ex1, ddof=1))
    s2 = float(np.std(ex2, ddof=1))
    sr1 = mu1 / s1 if s1 > 1e-15 else 0.0
    sr2 = mu2 / s2 if s2 > 1e-15 else 0.0
    rho = float(np.corrcoef(ex1, ex2)[0, 1]) if (s1 > 1e-15 and s2 > 1e-15) else 0.0
    rho = max(-0.9999, min(0.9999, rho))

    theta = (1.0 / n) * (
        2.0 * (1.0 - rho) + 0.5 * (sr1 * sr1 + sr2 * sr2 - 2.0 * sr1 * sr2 * rho * rho)
    )
    se_daily = math.sqrt(max(1e-18, theta))
    z_stat = (sr1 - sr2) / se_daily
    p_val = 2.0 * (1.0 - normal_cdf(abs(z_stat)))

    scale = math.sqrt(252.0)
    return SharpeDiffTestResult(
        method="Jobson-Korkie-Memmel",
        n_obs=n,
        sharpe_sys_ann=sr1 * scale,
        sharpe_bh_ann=sr2 * scale,
        delta_sharpe_ann=(sr1 - sr2) * scale,
        se_delta_ann=se_daily * scale,
        stat=z_stat,
        p_value=float(min(1.0, max(0.0, p_val))),
    )


def _hac_sharpe_diff_se(
    ex1_seeds: Sequence[np.ndarray],
    ex2_seeds: Sequence[np.ndarray],
    hac_lags: int = 5,
) -> tuple[float, float, float, float]:
    """Compute Ledoit-Wolf (2008) HAC standard error of daily (SR1 - SR2) across seed blocks."""
    ex1_all = np.concatenate(ex1_seeds)
    ex2_all = np.concatenate(ex2_seeds)
    n = len(ex1_all)
    mu1 = float(np.mean(ex1_all))
    mu2 = float(np.mean(ex2_all))
    g1 = float(np.mean(ex1_all * ex1_all))
    g2 = float(np.mean(ex2_all * ex2_all))
    var1 = max(1e-15, g1 - mu1 * mu1)
    var2 = max(1e-15, g2 - mu2 * mu2)
    s1 = math.sqrt(var1)
    s2 = math.sqrt(var2)
    sr1 = mu1 / s1
    sr2 = mu2 / s2

    # Gradient of f(mu1, mu2, gamma1, gamma2) = mu1/sqrt(g1 - mu1^2) - mu2/sqrt(g2 - mu2^2)
    grad = np.array(
        [
            g1 / (s1**3),
            -g2 / (s2**3),
            -0.5 * mu1 / (s1**3),
            0.5 * mu2 / (s2**3),
        ],
        dtype=np.float64,
    )

    psi = np.zeros((4, 4), dtype=np.float64)
    for b1, b2 in zip(ex1_seeds, ex2_seeds, strict=True):
        m = np.column_stack([b1 - mu1, b2 - mu2, b1 * b1 - g1, b2 * b2 - g2])
        psi += m.T @ m
        max_lag = min(hac_lags, len(m) - 1)
        for lag in range(1, max_lag + 1):
            w = 1.0 - lag / (hac_lags + 1.0)
            gamma_k = m[lag:].T @ m[:-lag]
            psi += w * (gamma_k + gamma_k.T)

    psi /= float(n)
    asym_var = float(grad @ psi @ grad) / float(n)
    se_daily = math.sqrt(max(1e-18, asym_var))
    return (sr1, sr2, sr1 - sr2, se_daily)


def ledoit_wolf_sharpe_test(
    sys_returns_by_seed: Sequence[np.ndarray],
    bh_returns_by_seed: Sequence[np.ndarray],
    risk_free_annual: float = 0.044,
    hac_lags: int = 5,
    expected_block_len: float = 10.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[SharpeDiffTestResult, SharpeDiffTestResult]:
    """Ledoit-Wolf (2008) HAC asymptotic test AND studentized stationary bootstrap test."""
    rf_daily = risk_free_annual / 252.0
    ex1_seeds = [np.asarray(r, dtype=np.float64) - rf_daily for r in sys_returns_by_seed]
    ex2_seeds = [np.asarray(r, dtype=np.float64) - rf_daily for r in bh_returns_by_seed]
    n_obs = sum(len(x) for x in ex1_seeds)

    sr1, sr2, diff_daily, se_daily = _hac_sharpe_diff_se(ex1_seeds, ex2_seeds, hac_lags=hac_lags)
    z_hac = diff_daily / se_daily
    p_hac = 2.0 * (1.0 - normal_cdf(abs(z_hac)))
    scale = math.sqrt(252.0)

    hac_res = SharpeDiffTestResult(
        method=f"Ledoit-Wolf-HAC(L={hac_lags})",
        n_obs=n_obs,
        sharpe_sys_ann=sr1 * scale,
        sharpe_bh_ann=sr2 * scale,
        delta_sharpe_ann=diff_daily * scale,
        se_delta_ann=se_daily * scale,
        stat=z_hac,
        p_value=float(min(1.0, max(0.0, p_hac))),
    )

    # Studentized stationary bootstrap p-value within each seed block
    rng = np.random.default_rng(seed)
    p_geom = 1.0 / max(1.0, expected_block_len)
    t_obs = abs(z_hac)
    exceed = 0
    for _ in range(n_boot):
        b_ex1: list[np.ndarray] = []
        b_ex2: list[np.ndarray] = []
        for s1_arr, s2_arr in zip(ex1_seeds, ex2_seeds, strict=True):
            idx = _stationary_bootstrap_indices(len(s1_arr), p_geom, rng)
            b_ex1.append(s1_arr[idx])
            b_ex2.append(s2_arr[idx])
        _, _, b_diff, b_se = _hac_sharpe_diff_se(b_ex1, b_ex2, hac_lags=hac_lags)
        t_star = abs(b_diff - diff_daily) / b_se
        if t_star >= t_obs:
            exceed += 1

    p_boot = (exceed + 1.0) / (n_boot + 1.0)
    boot_res = SharpeDiffTestResult(
        method=f"Ledoit-Wolf-Studentized-Boot(B={n_boot},b={expected_block_len:.0f})",
        n_obs=n_obs,
        sharpe_sys_ann=sr1 * scale,
        sharpe_bh_ann=sr2 * scale,
        delta_sharpe_ann=diff_daily * scale,
        se_delta_ann=se_daily * scale,
        stat=t_obs,
        p_value=float(p_boot),
    )
    return (hac_res, boot_res)


def _stationary_bootstrap_indices(
    length: int,
    p_geom: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate Politis-Romano (1994) circular stationary bootstrap index sequence."""
    out = np.empty(length, dtype=np.int64)
    pos = int(rng.integers(0, length))
    out[0] = pos
    u = rng.random(length)
    jumps = rng.integers(0, length, size=length)
    for t in range(1, length):
        pos = int(jumps[t]) if u[t] < p_geom else (pos + 1) % length
        out[t] = pos
    return out


class StationaryBootstrapSummary(BaseModel):
    """Politis-Romano stationary bootstrap 95% confidence intervals on paired differences."""

    model_config = ConfigDict(frozen=True)

    expected_block_len: float
    n_boot: int
    delta_sharpe_mean: float
    delta_sharpe_ci95: tuple[float, float]
    delta_return_mean: float
    delta_return_ci95: tuple[float, float]
    delta_maxdd_mean: float
    delta_maxdd_ci95: tuple[float, float]


def _max_drawdown_from_returns(rets: np.ndarray) -> float:
    """Compute maximum drawdown from daily simple return array."""
    nav_w0 = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    peaks = np.maximum.accumulate(nav_w0)
    return float(np.min((nav_w0 - peaks) / peaks))


def stationary_bootstrap_paired(
    sys_returns_by_seed: Sequence[np.ndarray],
    bh_returns_by_seed: Sequence[np.ndarray],
    risk_free_annual: float = 0.044,
    expected_block_len: float = 10.0,
    n_boot: int = 2000,
    seed: int = 42,
) -> StationaryBootstrapSummary:
    """Compute Politis-Romano stationary bootstrap 95% CIs over paired NAV return series."""
    rf_daily = risk_free_annual / 252.0
    p_geom = 1.0 / max(1.0, expected_block_len)
    rng = np.random.default_rng(seed)

    def _stats_for_pairs(
        r1_list: Sequence[np.ndarray],
        r2_list: Sequence[np.ndarray],
    ) -> tuple[float, float, float]:
        d_sh: list[float] = []
        d_ret: list[float] = []
        d_dd: list[float] = []
        for r1, r2 in zip(r1_list, r2_list, strict=True):
            n = len(r1)
            ex1 = r1 - rf_daily
            ex2 = r2 - rf_daily
            s1 = float(np.std(ex1, ddof=1))
            s2 = float(np.std(ex2, ddof=1))
            sr1 = (float(np.mean(ex1)) / s1) * math.sqrt(252.0) if s1 > 1e-15 else 0.0
            sr2 = (float(np.mean(ex2)) / s2) * math.sqrt(252.0) if s2 > 1e-15 else 0.0
            d_sh.append(sr1 - sr2)

            nav1 = np.cumprod(1.0 + r1)
            nav2 = np.cumprod(1.0 + r2)
            ret1 = float(nav1[-1] ** (252.0 / n) - 1.0)
            ret2 = float(nav2[-1] ** (252.0 / n) - 1.0)
            d_ret.append(ret1 - ret2)

            d_dd.append(_max_drawdown_from_returns(r1) - _max_drawdown_from_returns(r2))
        return (float(np.mean(d_sh)), float(np.mean(d_ret)), float(np.mean(d_dd)))

    obs_sh, obs_ret, obs_dd = _stats_for_pairs(sys_returns_by_seed, bh_returns_by_seed)

    boot_sh = np.empty(n_boot, dtype=np.float64)
    boot_ret = np.empty(n_boot, dtype=np.float64)
    boot_dd = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        b1: list[np.ndarray] = []
        b2: list[np.ndarray] = []
        for s1, s2 in zip(sys_returns_by_seed, bh_returns_by_seed, strict=True):
            idx = _stationary_bootstrap_indices(len(s1), p_geom, rng)
            b1.append(s1[idx])
            b2.append(s2[idx])
        sh, rt, dd = _stats_for_pairs(b1, b2)
        boot_sh[b] = sh
        boot_ret[b] = rt
        boot_dd[b] = dd

    return StationaryBootstrapSummary(
        expected_block_len=expected_block_len,
        n_boot=n_boot,
        delta_sharpe_mean=obs_sh,
        delta_sharpe_ci95=(
            float(np.percentile(boot_sh, 2.5)),
            float(np.percentile(boot_sh, 97.5)),
        ),
        delta_return_mean=obs_ret,
        delta_return_ci95=(
            float(np.percentile(boot_ret, 2.5)),
            float(np.percentile(boot_ret, 97.5)),
        ),
        delta_maxdd_mean=obs_dd,
        delta_maxdd_ci95=(
            float(np.percentile(boot_dd, 2.5)),
            float(np.percentile(boot_dd, 97.5)),
        ),
    )


class DeflatedSharpeResult(BaseModel):
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio accounting for multiple trials."""

    model_config = ConfigDict(frozen=True)

    n_obs: int
    n_trials: int
    observed_sharpe_ann: float
    observed_sharpe_daily: float
    trial_sharpe_std_daily: float
    sr0_threshold_daily: float
    sr0_threshold_ann: float
    skewness: float
    kurtosis_raw: float
    dsr: float


def deflated_sharpe_ratio(
    excess_returns: np.ndarray,
    trial_annual_sharpes: Sequence[float],
    periods_per_year: float = 252.0,
) -> DeflatedSharpeResult:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio on excess return series."""
    ex = np.asarray(excess_returns, dtype=np.float64)
    ex = ex[np.isfinite(ex)]
    n_obs = len(ex)
    if n_obs < 10:
        raise ValueError("Need >= 10 return observations for Deflated Sharpe Ratio.")

    mu = float(np.mean(ex))
    std = float(np.std(ex, ddof=1))
    sr_daily = mu / std if std > 1e-15 else 0.0
    sr_ann = sr_daily * math.sqrt(periods_per_year)

    z = (ex - mu) / std if std > 1e-15 else np.zeros_like(ex)
    skew = float(np.mean(z**3))
    kurt_raw = float(np.mean(z**4))  # Normal distribution = 3.0

    n_trials = max(1, len(trial_annual_sharpes))
    daily_trials = np.asarray(trial_annual_sharpes, dtype=np.float64) / math.sqrt(periods_per_year)
    if n_trials >= 2:
        trial_std = float(np.std(daily_trials, ddof=1))
        z1 = normal_ppf(1.0 - 1.0 / n_trials)
        z2 = normal_ppf(1.0 - 1.0 / (n_trials * math.e))
        sr0_daily = trial_std * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)
    else:
        trial_std = 0.0
        sr0_daily = 0.0

    denom_sq = max(1e-12, 1.0 - skew * sr_daily + ((kurt_raw - 1.0) / 4.0) * (sr_daily**2))
    z_dsr = ((sr_daily - sr0_daily) * math.sqrt(max(1, n_obs - 1))) / math.sqrt(denom_sq)
    dsr_val = normal_cdf(z_dsr)

    return DeflatedSharpeResult(
        n_obs=n_obs,
        n_trials=n_trials,
        observed_sharpe_ann=sr_ann,
        observed_sharpe_daily=sr_daily,
        trial_sharpe_std_daily=trial_std,
        sr0_threshold_daily=sr0_daily,
        sr0_threshold_ann=sr0_daily * math.sqrt(periods_per_year),
        skewness=skew,
        kurtosis_raw=kurt_raw,
        dsr=float(min(1.0, max(0.0, dsr_val))),
    )


def permute_market_returns(
    market_df: pd.DataFrame,
    seed: int,
    zero_excess_drift_annual: float | None = None,
) -> pd.DataFrame:
    """Create a null-hypothesis market DataFrame by shuffling daily return vectors across time."""
    out = market_df.copy()
    tickers = [c for c in out.columns if c != "date"]
    px = out[tickers].to_numpy(dtype=np.float64)
    log_rets = np.diff(np.log(px), axis=0)

    if zero_excess_drift_annual is not None:
        # Center each asset's log returns to equal risk-free rate so zero drift edge remains
        target_daily_log = math.log(1.0 + zero_excess_drift_annual) / 252.0
        log_rets = log_rets - np.mean(log_rets, axis=0, keepdims=True) + target_daily_log

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(log_rets))
    shuffled_rets = log_rets[perm]

    recon = np.empty_like(px)
    recon[0] = px[0]
    recon[1:] = px[0] * np.exp(np.cumsum(shuffled_rets, axis=0))
    out[tickers] = np.round(recon, 4)
    _ = PRICE_QUANTUM
    return out
