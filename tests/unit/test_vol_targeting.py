"""Unit tests for Phase 3 EWMA covariance, within-class inverse-vol, and vol targeting."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from agents.optimizer import (
    OptimizerConfig,
    _eligible_assets,
    _project_target_weights,
    propose_portfolio_batch,
)
from agents.research import compute_market_signals
from assets.loader import load_asset_universe
from clients.loader import load_clients
from clients.models import ZERO, AccountState, ClientProfile
from compliance.engine import detect_drift, validate_batch
from compliance.loader import load_rules
from compliance.schemas import RemediationConstraints
from market.clock import SimulationClock
from market.generator import generate_synthetic_market
from market.loader import market_data_from_dataframe
from sim.metrics import compute_baseline_curves

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def test_research_ewma_covariance_is_psd_and_halt_resilient() -> None:
    """EWMA covariance matrix must stay finite, symmetric, PSD, and match vol diagonals."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    df = generate_synthetic_market(assets, n_days=100, seed=5, start_date=date(2024, 1, 2))
    df.loc[75:82, "SPY"] = float("nan")
    md = market_data_from_dataframe(df, assets=assets)
    clock = SimulationClock(md, warmup_ticks=60)

    sig = compute_market_signals(
        tick=25,
        date_str=clock.date_for_tick(25),
        visible_prices=clock.visible_history(25, max_window=120),
        assets=assets,
    )
    tickers = list(assets.tickers())
    n = len(tickers)
    cov_mat = np.array([[sig.asset_cov[ti][tj] for tj in tickers] for ti in tickers])
    assert cov_mat.shape == (n, n)
    assert np.all(np.isfinite(cov_mat))
    assert np.allclose(cov_mat, cov_mat.T, atol=1e-12)
    assert np.allclose(np.sqrt(np.diag(cov_mat)), [sig.asset_volatility[t] for t in tickers])
    eigvals = np.linalg.eigvalsh(cov_mat)
    assert float(np.min(eigvals)) > 0.0


def test_class_inv_vol_and_vol_target_scales_down_into_tbills_safely() -> None:
    """High forecast covariance must de-risk into T-bills while holding all caps valid."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    prices: dict[str, Decimal | None] = {t: Decimal("100.00") for t in assets.tickers()}
    client = ClientProfile(
        client_id="P3-VT",
        name="Vol Target Client",
        risk_band="growth",
        horizon_years=Decimal("12.0"),
        liquidity_need_pct=Decimal("0.05"),
        max_settlement_days=3,
        initial_cash=Decimal("100000.00"),
        initial_holdings={},
    )
    band = rules.get_band(client.risk_band)
    eligible = _eligible_assets(client, band, assets, prices, RemediationConstraints())

    calm_vols = {t: assets.get(t).base_volatility for t in assets.tickers()}
    calm_cov = {
        ti: {tj: (calm_vols[ti] ** 2 if ti == tj else 0.0) for tj in assets.tickers()}
        for ti in assets.tickers()
    }
    stress_vols = {
        t: (assets.get(t).base_volatility * (1.0 if assets.get(t).is_cash_equivalent else 3.0))
        for t in assets.tickers()
    }
    stress_cov = {
        ti: {tj: (stress_vols[ti] ** 2 if ti == tj else 0.0) for tj in assets.tickers()}
        for ti in assets.tickers()
    }
    zero_mom = {t: 0.0 for t in assets.tickers()}
    cfg = OptimizerConfig(strategy_mode="class_inv_vol", target_vol_mult=1.0)

    w_calm, _, res_calm = _project_target_weights(
        client, band, eligible, zero_mom, calm_vols, 1.0, rules.remediation_buffer, calm_cov, cfg
    )
    w_stress, _, res_stress = _project_target_weights(
        client,
        band,
        eligible,
        zero_mom,
        stress_vols,
        1.0,
        rules.remediation_buffer,
        stress_cov,
        cfg,
    )
    assert res_calm <= 1e-6 and res_stress <= 1e-6
    # Within equity class, lower-vol SPY must outweigh higher-vol QQQ
    assert w_calm["SPY"] > w_calm["QQQ"]

    tbill_calm = sum(w_calm.get(t, ZERO) for t in ("SGOV", "SHV"))
    tbill_stress = sum(w_stress.get(t, ZERO) for t in ("SGOV", "SHV"))
    assert tbill_stress > tbill_calm + Decimal("0.20")

    # Propose batch on tick 0 under stress covariance and verify ComplianceGate passes
    state = AccountState(
        client_id=client.client_id,
        tick=0,
        settled_cash=Decimal("100000.00"),
        holdings={},
        cost_basis={},
        initial_capital=Decimal("100000.00"),
        last_known_prices={t: Decimal("100.00") for t in assets.tickers()},
    )
    drift = detect_drift(client, state, prices, assets, rules)
    batch = propose_portfolio_batch(
        client,
        state,
        drift,
        prices,
        zero_mom,
        stress_vols,
        1.0,
        assets,
        rules,
        config=cfg,
        signals_cov=stress_cov,
    )
    verdict = validate_batch(client, state, batch, prices, assets, rules)
    assert verdict.allowed


def test_suitability_baseline_curves_remain_frozen() -> None:
    """Static suitability baseline curves must remain deterministic and invariant."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    clients = load_clients(DATA_DIR / "sample_clients.json")[:5]
    df = generate_synthetic_market(assets, n_days=80, seed=1, start_date=date(2024, 1, 2))
    md = market_data_from_dataframe(df, assets=assets)
    clock = SimulationClock(md, warmup_ticks=60)
    eq1, suit1 = compute_baseline_curves(clock, clients, assets, rules)
    eq2, suit2 = compute_baseline_curves(clock, clients, assets, rules)
    assert eq1 == eq2
    assert suit1 == suit2
