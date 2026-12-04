"""Adversarial, out-of-sample override, malformed-input, concurrency, and crash-resume tests."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd

from assets.loader import load_asset_universe
from clients.loader import load_clients
from clients.models import ZERO, ClientProfile
from compliance.loader import load_rules
from compliance.schemas import ProposedBatch, ProposedOrder
from ledger.store import PortfolioLedger, init_account_state
from market.clock import SimulationClock
from market.generator import generate_synthetic_market
from market.loader import load_market_data
from sim.runner import run_simulation

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def test_adversarial_crash_and_rate_shock_zero_breaches(tmp_path: Path) -> None:
    """System must sustain zero active/unresolved breaches under crash and rate-shock regimes."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    clients = load_clients(DATA_DIR / "sample_clients.json")

    scenarios = [("crash", "adversarial_crash.csv"), ("rate_shock", "adversarial_rate_shock.csv")]
    for name, fname in scenarios:
        market = load_market_data(DATA_DIR / fname, assets=assets)
        clock = SimulationClock(market, warmup_ticks=60)
        res = run_simulation(
            clock=clock,
            clients=clients,
            assets=assets,
            rules=rules,
            run_id=f"adv-{name}",
            workers=1,
            output_dir=tmp_path,
        )
        assert res.summary.active_breach_count == 0, f"{name} had active breaches"
        assert res.summary.unresolved_breach_count == 0, f"{name} left drift unresolved"
        assert res.summary.double_fill_count == 0
        assert res.summary.max_conservation_error == ZERO


def test_unseen_override_tickers_and_sixth_risk_band(tmp_path: Path) -> None:
    """Inject brand-new asset universe, unseen 6th risk band, and new market CSV via overrides."""
    # Unseen asset tickers (NVDA, AGG, BIL)
    custom_assets_path = tmp_path / "custom_assets.yaml"
    custom_assets_path.write_text(
        """
assets:
  - ticker: BIL
    name: 1-3 Month T-Bill
    asset_class: tbill_cash
    duration_years: "0.20"
    credit_rating: AAA
    liquidity_tier: T0
    settlement_days: 0
    spread_bps: "1.0"
    base_volatility: 0.006
  - ticker: AGG
    name: Core Aggregate Bond
    asset_class: ig_credit
    duration_years: "6.00"
    credit_rating: AA
    liquidity_tier: T1
    settlement_days: 1
    spread_bps: "3.0"
    base_volatility: 0.055
  - ticker: NVDA
    name: Unseen Growth Equity
    asset_class: equity
    duration_years: "0.00"
    credit_rating: NR
    liquidity_tier: T1
    settlement_days: 1
    spread_bps: "5.0"
    base_volatility: 0.380
""",
        encoding="utf-8",
    )

    # 6th unseen risk band: barbell_income
    custom_rules_path = tmp_path / "custom_rules.yaml"
    custom_rules_path.write_text(
        """
version: "2.0.0-custom"
settled_cash_policy: "settled_cash"
max_daily_turnover_pct: "0.20"
risk_bands:
  barbell_income:
    max_equity_pct: "0.40"
    min_cash_pct: "0.15"
    max_single_asset_pct: "0.45"
    max_hy_credit_pct: "0.00"
    max_duration_years: "8.0"
    max_portfolio_duration_years: "4.5"
    horizon_duration_multiplier: "1.5"
    max_credit_rank: 3
    max_settlement_days: 1
""",
        encoding="utf-8",
    )

    custom_clients_path = tmp_path / "custom_clients.json"
    custom_clients_payload = {
        "clients": [
            {
                "client_id": "OOS-001",
                "name": "Unseen Band Client",
                "risk_band": "barbell_income",
                "horizon_years": "8.0",
                "liquidity_need_pct": "0.15",
                "max_settlement_days": 1,
                "initial_cash": "250000.00",
                "initial_holdings": {},
            }
        ]
    }
    custom_clients_path.write_text(json.dumps(custom_clients_payload), encoding="utf-8")

    assets = load_asset_universe(custom_assets_path)
    rules = load_rules(custom_rules_path)
    clients = load_clients(custom_clients_path)
    market_df = generate_synthetic_market(assets, n_days=180, seed=777, start_date=date(2025, 1, 2))
    market_csv = tmp_path / "oos_market.csv"
    market_df.to_csv(market_csv, index=False)

    market = load_market_data(market_csv, assets=assets)
    clock = SimulationClock(market, warmup_ticks=30)
    res = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="oos-override",
        workers=1,
        output_dir=tmp_path,
    )
    assert res.summary.active_breach_count == 0
    assert res.summary.unresolved_breach_count == 0
    assert res.summary.max_conservation_error == ZERO


def test_malformed_market_data_with_halts_and_duplicates(tmp_path: Path) -> None:
    """Market CSV with duplicate dates, bad date strings, and NaN/zero price halts stays safe."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    clients = load_clients(DATA_DIR / "sample_clients.json")[:5]

    raw_df = generate_synthetic_market(assets, n_days=120, seed=33)
    # Inject NaN halt, zero price halt, duplicate date row, and invalid date row
    raw_df.loc[40:44, "SPY"] = float("nan")
    raw_df.loc[55, "HYG"] = 0.0
    malformed_csv = tmp_path / "malformed_market.csv"
    bad_row = raw_df.iloc[[10]].copy()
    bad_row["date"] = "not-a-date"
    combined = pd.concat([raw_df.iloc[[10]], raw_df, bad_row], ignore_index=True)
    combined.to_csv(malformed_csv, index=False)

    market = load_market_data(malformed_csv, assets=assets)
    assert len(market.warnings) >= 3
    clock = SimulationClock(market, warmup_ticks=25)
    res = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="malformed-run",
        workers=1,
        output_dir=tmp_path,
    )
    assert res.summary.active_breach_count == 0
    assert res.summary.max_conservation_error == ZERO


def test_parallel_workers_parity_and_checkpoint_resume(tmp_path: Path) -> None:
    """Verify workers=2 parity with workers=1 AND bit-for-bit checkpoint crash-resume."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    clients = load_clients(DATA_DIR / "sample_clients.json")[:15]
    market = load_market_data(DATA_DIR / "sample_market.csv", assets=assets)
    clock = SimulationClock(market, warmup_ticks=60)

    # 1. Full uninterrupted sequential run (100 ticks)
    seq_dir = tmp_path / "seq"
    seq_res = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="parity-run",
        workers=1,
        max_ticks=100,
        checkpoint_every=25,
        output_dir=seq_dir,
    )

    # 2. Full uninterrupted parallel run (workers=2)
    par_dir = tmp_path / "par"
    par_res = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="parity-run",
        workers=2,
        max_ticks=100,
        checkpoint_every=25,
        output_dir=par_dir,
    )

    for cid in [c.client_id for c in clients]:
        assert seq_res.final_states[cid].settled_cash == par_res.final_states[cid].settled_cash
        assert seq_res.final_states[cid].holdings == par_res.final_states[cid].holdings
        assert seq_res.nav_history[cid] == par_res.nav_history[cid]

    # 3. Crash-and-resume test: interrupt at tick 60 (checkpoint saved at 49, ticks 50..59 dirty),
    # then resume to tick 100 and assert bit-for-bit equality with uninterrupted run!
    res_dir = tmp_path / "resume"
    _ = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="crash-resume",
        workers=1,
        max_ticks=60,
        checkpoint_every=25,  # checkpoints at ticks 24 and 49
        output_dir=res_dir,
    )
    resumed = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="crash-resume",
        workers=1,
        max_ticks=100,
        checkpoint_every=25,
        output_dir=res_dir,
        resume=True,
    )
    for cid in [c.client_id for c in clients]:
        assert resumed.final_states[cid].settled_cash == seq_res.final_states[cid].settled_cash
        assert resumed.final_states[cid].holdings == seq_res.final_states[cid].holdings
        assert resumed.nav_history[cid] == seq_res.nav_history[cid]


def test_duplicate_tick_dispatch_never_double_fills(tmp_path: Path) -> None:
    """Simulating concurrent duplicate tick commits for same client produces zero double-fills."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    prices: dict[str, Decimal | None] = {t: Decimal("100.00") for t in assets.tickers()}
    client = ClientProfile(
        client_id="RACE-01",
        name="Race Test",
        risk_band="growth",
        horizon_years=Decimal("10.0"),
        liquidity_need_pct=Decimal("0.05"),
        max_settlement_days=3,
        initial_cash=Decimal("100000.00"),
        initial_holdings={},
    )
    state0 = init_account_state(client, prices)
    ledger = PortfolioLedger(
        run_id="race-test",
        clients={client.client_id: client},
        initial_states={client.client_id: state0},
        assets=assets,
        rules=rules,
        db_path=tmp_path / "race.db",
    )
    try:
        batch = ProposedBatch(
            client_id=client.client_id,
            tick=0,
            orders=(ProposedOrder(ticker="SPY", side="BUY", quantity=Decimal("50")),),
        )
        s1, _, _ = ledger.execute_batch(batch, "2024-04-01", prices)
        s2, tx2, _ = ledger.execute_batch(batch, "2024-04-01", prices)
        assert s1.holdings["SPY"] == Decimal("50.000000")
        assert s2.holdings["SPY"] == Decimal("50.000000")
        assert tx2 == ZERO
        assert s2.settled_cash == s1.settled_cash
    finally:
        ledger.close()
