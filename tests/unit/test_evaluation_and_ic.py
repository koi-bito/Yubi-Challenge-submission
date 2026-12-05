"""Unit tests for Phase 1 dev/holdout guard, DataFrame loader, Student-t math, and IC."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from assets.loader import load_asset_universe
from clients.loader import load_clients
from clients.models import ZERO
from compliance.loader import load_rules
from market.generator import generate_synthetic_market
from market.loader import load_market_data, market_data_from_dataframe
from sim.evaluation import (
    DEV_SEEDS,
    HOLDOUT_SEEDS,
    assert_seeds_allowed,
    compute_ic_diagnostic,
    run_paired_seed_suite,
    student_t_crit_95,
    student_t_two_sided_pvalue,
    summarize_sample,
)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def test_market_data_from_dataframe_matches_csv(tmp_path: Path) -> None:
    """In-memory MarketData normalization must match CSV round-trip bit-for-bit."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    df = generate_synthetic_market(
        assets=assets,
        n_days=80,
        seed=7,
        regime="normal",
        start_date=date(2024, 1, 2),
    )
    csv_path = tmp_path / "mkt.csv"
    df.to_csv(csv_path, index=False)

    from_csv = load_market_data(csv_path, assets=assets)
    from_df = market_data_from_dataframe(df, assets=assets)

    assert from_df.dates == from_csv.dates
    assert from_df.tickers == from_csv.tickers
    assert from_df.decimal_rows == from_csv.decimal_rows
    assert from_df.prices_df.equals(from_csv.prices_df)


def test_holdout_seed_guard() -> None:
    """Holdout seeds 1000..1029 must be blocked unless explicitly unlocked for freeze."""
    assert set(DEV_SEEDS).isdisjoint(HOLDOUT_SEEDS)
    assert len(DEV_SEEDS) == 30
    assert len(HOLDOUT_SEEDS) == 30

    assert_seeds_allowed(DEV_SEEDS)
    with pytest.raises(ValueError, match="held-out seeds"):
        assert_seeds_allowed([1, 2, 1000])
    assert_seeds_allowed(HOLDOUT_SEEDS, allow_holdout=True)

    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    with pytest.raises(ValueError, match="held-out seeds"):
        compute_ic_diagnostic(assets=assets, seeds=(1005,))


def test_student_t_statistics_accuracy() -> None:
    """Verify exact Student-t p-values and 95% critical values against known references."""
    assert student_t_two_sided_pvalue(0.0, 29) == pytest.approx(1.0, abs=1e-12)
    assert student_t_crit_95(29) == pytest.approx(2.04523, abs=1e-4)
    assert student_t_two_sided_pvalue(2.04523, 29) == pytest.approx(0.05, abs=1e-4)
    assert student_t_crit_95(1) == pytest.approx(12.7062, abs=1e-3)

    summary = summarize_sample([-1.0, 0.0, 1.0])
    assert summary.mean == pytest.approx(0.0, abs=1e-12)
    assert summary.contains_zero is True


def test_ic_diagnostic_and_paired_suite_smoke() -> None:
    """Smoke-test IC diagnostic and single-seed paired CRN evaluation."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    clients = load_clients(DATA_DIR / "sample_clients.json")[:5]

    ic_rep = compute_ic_diagnostic(assets=assets, seeds=(1, 2, 3), horizons=(1, 5))
    assert len(ic_rep.cross_sectional) > 0
    vol_map = {(b.label, b.horizon_days): b for b in ic_rep.volatility_forecast}
    assert vol_map[("noncash_ts_realized_vol", 5)].summary.mean > 0.20

    records, paired = run_paired_seed_suite(
        assets=assets,
        clients=clients,
        rules=rules,
        seeds=(1,),
        max_workers=1,
    )
    assert len(records) == 1
    rec = records[0]
    assert len(rec.agg_system_nav) == 504
    assert len(rec.agg_suitability_nav) == 504
    assert rec.max_conservation_error == ZERO
    assert paired.all_invariants_zero is True
    assert paired.delta_sharpe.mean == pytest.approx(
        rec.system_stats.sharpe_ratio - rec.suitability_baseline.sharpe_ratio, abs=1e-12
    )
