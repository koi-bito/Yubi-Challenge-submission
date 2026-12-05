"""Phase 5 Verification: workers=4 parity, workers=4 SIGKILL resume, and contradictory profiles."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from assets.loader import load_asset_universe
from clients.loader import load_clients
from clients.models import ZERO, ClientProfile
from compliance.loader import load_rules
from compliance.models import RiskBandRule
from market.clock import SimulationClock
from market.generator import generate_synthetic_market
from market.loader import load_market_data, market_data_from_dataframe
from sim.runner import run_simulation

from .test_crash_resume_hash import (
    _hash_checkpoint_final_state,
    _hash_deterministic_summary,
    _poll_until_checkpoint_and_dirty_tick,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "data"


def test_workers4_exact_parity_with_sequential(tmp_path: Path) -> None:
    """Verify bit-for-bit state and NAV parity between workers=1 and workers=4 (50 accounts)."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    clients = load_clients(DATA_DIR / "sample_clients.json")
    market = load_market_data(DATA_DIR / "sample_market.csv", assets=assets)
    clock = SimulationClock(market, warmup_ticks=60)

    seq_res = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="w4-parity",
        workers=1,
        max_ticks=80,
        checkpoint_every=25,
        output_dir=tmp_path / "seq",
    )
    par_res = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="w4-parity",
        workers=4,
        max_ticks=80,
        checkpoint_every=25,
        output_dir=tmp_path / "par",
    )

    for c in clients:
        s1 = seq_res.final_states[c.client_id]
        s4 = par_res.final_states[c.client_id]
        assert s1.settled_cash == s4.settled_cash
        assert s1.holdings == s4.holdings
        assert s1.cost_basis == s4.cost_basis
        assert s1.pending_receivables == s4.pending_receivables
        assert s1.cumulative_tx_costs == s4.cumulative_tx_costs
        assert seq_res.nav_history[c.client_id] == par_res.nav_history[c.client_id]


def test_workers4_kill9_crash_resume_identical_hash(tmp_path: Path) -> None:
    """Kill live CLI running at --workers 4 mid-run and assert identical resumed final hash."""
    max_ticks = 120
    checkpoint_every = 25
    baseline_dir = tmp_path / "base_w4"
    crash_dir = tmp_path / "crash_w4"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    crash_dir.mkdir(parents=True, exist_ok=True)

    base_cmd = [
        sys.executable,
        "-m",
        "sim.cli",
        "--run-id",
        "w4-kill9-base",
        "--max-ticks",
        str(max_ticks),
        "--checkpoint-every",
        str(checkpoint_every),
        "--workers",
        "4",
        "--output-dir",
        str(baseline_dir),
    ]
    base_proc = subprocess.run(
        base_cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert base_proc.returncode == 0, base_proc.stderr
    base_summary = json.loads((baseline_dir / "w4-kill9-base_summary.json").read_text())

    crash_cmd = [
        sys.executable,
        "-m",
        "sim.cli",
        "--run-id",
        "w4-kill9-resumed",
        "--max-ticks",
        str(max_ticks),
        "--checkpoint-every",
        str(checkpoint_every),
        "--workers",
        "4",
        "--output-dir",
        str(crash_dir),
    ]
    crash_db = crash_dir / "w4-kill9-resumed.db"
    with (
        (crash_dir / "out.log").open("w", encoding="utf-8") as out_fh,
        (crash_dir / "err.log").open("w", encoding="utf-8") as err_fh,
    ):
        proc = subprocess.Popen(
            crash_cmd,
            cwd=str(REPO_ROOT),
            stdout=out_fh,
            stderr=err_fh,
            text=True,
        )
        try:
            _poll_until_checkpoint_and_dirty_tick(
                proc=proc,
                db_path=crash_db,
                run_id="w4-kill9-resumed",
                target_checkpoint_tick=49,
                timeout_sec=60.0,
            )
        finally:
            proc.kill()
            proc.wait(timeout=15)

    res_proc = subprocess.run(
        [*crash_cmd, "--resume"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert res_proc.returncode == 0, res_proc.stderr
    res_summary = json.loads((crash_dir / "w4-kill9-resumed_summary.json").read_text())

    assert _hash_deterministic_summary(res_summary) == _hash_deterministic_summary(base_summary)
    base_tick, base_hash = _hash_checkpoint_final_state(
        baseline_dir / "w4-kill9-base.db", "w4-kill9-base"
    )
    res_tick, res_hash = _hash_checkpoint_final_state(crash_db, "w4-kill9-resumed")
    assert res_tick == base_tick == max_ticks - 1
    assert res_hash == base_hash


def test_contradictory_profiles_and_schema_validation(tmp_path: Path) -> None:
    """Verify contradictory rules fail validation and conflicting client books remediate safely."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")

    # 1. Schema validators must reject contradictory rules and unknown bands fail-closed
    with pytest.raises(ValueError, match="max_portfolio_duration_years"):
        RiskBandRule(
            max_equity_pct=Decimal("0.30"),
            min_cash_pct=Decimal("0.10"),
            max_single_asset_pct=Decimal("0.35"),
            max_hy_credit_pct=Decimal("0.00"),
            max_duration_years=Decimal("2.0"),
            max_portfolio_duration_years=Decimal("5.0"),
            horizon_duration_multiplier=Decimal("1.5"),
            max_credit_rank=3,
            max_settlement_days=2,
        )
    with pytest.raises(KeyError, match="Unknown risk_band"):
        rules.get_band("nonexistent_band")
    with pytest.raises(ValueError):
        ClientProfile(
            client_id="BAD-CASH",
            name="Bad",
            risk_band="moderate",
            horizon_years=Decimal("0"),
            liquidity_need_pct=Decimal("0.10"),
            max_settlement_days=2,
            initial_cash=Decimal("100.00"),
        )

    # 2. Verify init_account_state fails closed when an initial holding lacks a tick-0 price
    from ledger.store import init_account_state

    bad_df = generate_synthetic_market(assets, n_days=90, seed=11)
    bad_df.loc[60, "TLT"] = float("nan")
    bad_md = market_data_from_dataframe(bad_df, assets=assets)
    bad_clock = SimulationClock(bad_md, warmup_ticks=60)
    conflicting_client = ClientProfile(
        client_id="CONTRA-MIX",
        name="Conflicting Constraints",
        risk_band="aggressive",
        horizon_years=Decimal("1.0"),  # Tightens duration cap to 1.5y despite aggressive band!
        liquidity_need_pct=Decimal("0.55"),  # > aggressive min_cash 5%
        max_settlement_days=0,  # Only T0 assets allowed
        custom_max_equity_pct=Decimal("0.0"),  # Zero equity allowed
        initial_cash=Decimal("10000.00"),
        initial_holdings={
            "SPY": Decimal("250"),  # Violates custom_max_equity_pct=0 & T+1
            "TLT": Decimal("300"),  # Violates 1.5y duration cap & T+1
            "HYG": Decimal("200"),  # Violates T+3 settlement cap
        },
    )
    with pytest.raises(ValueError, match="invalid tick-0 price"):
        init_account_state(conflicting_client, bad_clock.current_prices(0))

    # 3. All asset classes excluded + conflicting client with valid tick-0 prices -> safe
    all_excluded = ClientProfile(
        client_id="CONTRA-EXCL",
        name="Exclude Everything",
        risk_band="aggressive",
        horizon_years=Decimal("15.0"),
        liquidity_need_pct=Decimal("0.05"),
        max_settlement_days=3,
        initial_cash=Decimal("100000.00"),
        initial_holdings={"SPY": Decimal("500")},  # Ineligible -> must liquidate to cash!
        excluded_asset_classes=("equity", "sovereign_bond", "ig_credit", "hy_credit", "tbill_cash"),
    )
    df = generate_synthetic_market(assets, n_days=90, seed=11)
    md = market_data_from_dataframe(df, assets=assets)
    clock = SimulationClock(md, warmup_ticks=60)

    res = run_simulation(
        clock=clock,
        clients=(all_excluded, conflicting_client),
        assets=assets,
        rules=rules,
        run_id="contra-test",
        workers=1,
        output_dir=tmp_path,
    )
    s = res.summary
    assert s.active_breach_count == 0
    assert s.unresolved_breach_count == 0
    assert s.double_fill_count == 0
    assert s.max_conservation_error == ZERO
    # All-excluded client must end 100% in settled cash
    assert res.final_states["CONTRA-EXCL"].holdings == {}
    # Conflicting client must liquidate SPY, TLT, and HYG immediately and hold zero equity
    assert "SPY" not in res.final_states["CONTRA-MIX"].holdings
    assert "TLT" not in res.final_states["CONTRA-MIX"].holdings
    assert "HYG" not in res.final_states["CONTRA-MIX"].holdings


def test_rerun_same_run_id_without_resume_resets_stale_db(tmp_path: Path) -> None:
    """Re-running with resume=False and an identical run_id wipes prior ledger files."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    clients = load_clients(DATA_DIR / "sample_clients.json")[:5]
    market = load_market_data(DATA_DIR / "sample_market.csv", assets=assets)
    clock = SimulationClock(market, warmup_ticks=60)

    r1 = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="rerun-same-id",
        workers=1,
        max_ticks=30,
        checkpoint_every=10,
        output_dir=tmp_path,
        resume=False,
    )
    r2 = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="rerun-same-id",
        workers=1,
        max_ticks=30,
        checkpoint_every=10,
        output_dir=tmp_path,
        resume=False,
    )

    assert r1.summary.total_proposals > 0
    assert r2.summary.total_proposals == r1.summary.total_proposals
    assert r2.summary.turnover_fee_drag_pct == pytest.approx(r1.summary.turnover_fee_drag_pct)
    assert r1.summary.double_fill_count == 0
    assert r2.summary.double_fill_count == 0
    assert r1.summary.unresolved_breach_count == 0
    assert r2.summary.unresolved_breach_count == 0
    assert r1.summary.max_conservation_error == ZERO
    assert r2.summary.max_conservation_error == ZERO
    assert _hash_deterministic_summary(
        r1.summary.model_dump(mode="json")
    ) == _hash_deterministic_summary(r2.summary.model_dump(mode="json"))
    assert r1.nav_history == r2.nav_history
    assert r1.final_states == r2.final_states

    with contextlib.closing(sqlite3.connect(tmp_path / "rerun-same-id.db")) as conn:
        dup_count = conn.execute(
            "SELECT COUNT(*) FROM audit_events WHERE final_outcome = 'DUPLICATE_SKIPPED'"
        ).fetchone()[0]
    assert dup_count == 0
