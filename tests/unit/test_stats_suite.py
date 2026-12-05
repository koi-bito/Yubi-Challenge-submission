"""Unit tests for Phase 4 statistical suite: JK-Memmel, Ledoit-Wolf, Bootstrap, DSR, Null."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from sim.stats import (
    deflated_sharpe_ratio,
    jobson_korkie_memmel,
    ledoit_wolf_sharpe_test,
    normal_cdf,
    normal_ppf,
    permute_market_returns,
    stationary_bootstrap_paired,
)


def test_normal_cdf_and_ppf_roundtrip() -> None:
    """Acklam inverse normal CDF must round-trip normal_cdf to < 1e-8 precision."""
    for p in (0.001, 0.025, 0.25, 0.5, 0.75, 0.975, 0.999):
        z = normal_ppf(p)
        assert normal_cdf(z) == pytest.approx(p, abs=1e-8)


def test_jobson_korkie_memmel_and_ledoit_wolf_detect_known_edge() -> None:
    """Both JK-Memmel and Ledoit-Wolf must distinguish strong true Sharpe gain from equal series."""
    rng = np.random.default_rng(123)
    n_seeds = 10
    n_days = 503
    common = rng.normal(0.0002, 0.01, size=(n_seeds, n_days))
    r_bh = common
    r_sys = common + 0.0012  # Clear positive daily alpha at zero extra variance

    jkm = jobson_korkie_memmel(r_sys.ravel(), r_bh.ravel(), risk_free_annual=0.044)
    assert jkm.delta_sharpe_ann > 1.0
    assert jkm.p_value < 1e-6

    lw_hac, lw_boot = ledoit_wolf_sharpe_test(
        [r_sys[i] for i in range(n_seeds)],
        [r_bh[i] for i in range(n_seeds)],
        risk_free_annual=0.044,
        n_boot=300,
    )
    assert lw_hac.delta_sharpe_ann == pytest.approx(jkm.delta_sharpe_ann, abs=1e-3)
    assert lw_hac.p_value < 1e-6
    assert lw_boot.p_value < 0.01

    # Identical series must yield zero difference and p=1.0
    jkm_same = jobson_korkie_memmel(r_bh.ravel(), r_bh.ravel(), risk_free_annual=0.044)
    assert jkm_same.delta_sharpe_ann == pytest.approx(0.0, abs=1e-12)
    assert jkm_same.p_value == pytest.approx(1.0, abs=1e-12)


def test_stationary_bootstrap_and_dsr_bounds() -> None:
    """Verify stationary bootstrap CI brackets mean and DSR penalizes multiple trials."""
    rng = np.random.default_rng(7)
    r_bh = [rng.normal(0.0002, 0.005, size=503) for _ in range(5)]
    r_sys = [r + 0.0005 for r in r_bh]

    sb = stationary_bootstrap_paired(r_sys, r_bh, expected_block_len=10.0, n_boot=400, seed=1)
    assert sb.delta_sharpe_ci95[0] < sb.delta_sharpe_mean < sb.delta_sharpe_ci95[1]
    assert sb.delta_return_ci95[0] < sb.delta_return_mean < sb.delta_return_ci95[1]
    assert sb.delta_sharpe_ci95[0] > 0.0

    ex = np.concatenate(r_sys) - 0.044 / 252.0
    dsr_1 = deflated_sharpe_ratio(ex, [1.5])
    dsr_20 = deflated_sharpe_ratio(ex, [0.2 + 0.05 * k for k in range(20)])
    assert 0.0 <= dsr_20.dsr <= dsr_1.dsr <= 1.0
    assert dsr_20.sr0_threshold_ann > 0.0


def test_permute_market_returns_preserves_endpoints_under_full_shuffle() -> None:
    """Shuffling daily return rows destroys ordering while preserving marginal returns."""
    df = pd.DataFrame(
        {
            "date": [f"2024-01-{i + 1:02d}" for i in range(10)],
            "SPY": [100.0 * math.exp(0.001 * i + 0.01 * ((-1) ** i)) for i in range(10)],
            "IEF": [100.0 * math.exp(0.0005 * i) for i in range(10)],
        }
    )
    shuf = permute_market_returns(df, seed=99)
    assert shuf.shape == df.shape
    assert shuf["SPY"].iloc[0] == pytest.approx(df["SPY"].iloc[0], abs=1e-4)
    # Zero-drift null enforces terminal price near risk-free growth
    null_df = permute_market_returns(df, seed=99, zero_excess_drift_annual=0.044)
    expected_terminal = df["SPY"].iloc[0] * (1.044 ** (9 / 252))
    assert null_df["SPY"].iloc[-1] == pytest.approx(expected_terminal, rel=1e-3)
