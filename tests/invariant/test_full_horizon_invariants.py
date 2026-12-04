"""Full 2-year x 50-account invariant verification suite."""

from __future__ import annotations

from pathlib import Path

from assets.loader import load_asset_universe
from clients.loader import load_clients
from clients.models import ZERO
from compliance.loader import load_rules
from ledger.store import PortfolioLedger
from market.clock import SimulationClock
from market.loader import load_market_data
from sim.runner import run_simulation

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def test_two_year_fifty_client_zero_breaches_and_conservation(tmp_path: Path) -> None:
    """Prove 0 active breaches, 0 unresolved passive drift, 0 double-fills, and 0 ledger error."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    clients = load_clients(DATA_DIR / "sample_clients.json")
    market = load_market_data(DATA_DIR / "sample_market.csv", assets=assets)
    clock = SimulationClock(market, warmup_ticks=60)

    result = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="inv-2yr",
        workers=1,
        output_dir=tmp_path,
    )
    s = result.summary
    assert s.total_clients == 50
    assert s.total_ticks == 504
    assert s.active_breach_count == 0
    assert s.unresolved_breach_count == 0
    assert s.double_fill_count == 0
    assert s.max_conservation_error == ZERO
    assert s.fail_closed_events == 0

    # Verify audit DB contains persistent queryable records
    assert result.db_path is not None
    rows = PortfolioLedger.query_audit_db(result.db_path, run_id="inv-2yr", limit=10)
    assert len(rows) > 0


def test_mid_run_compliance_exception_executes_zero_trades(tmp_path: Path) -> None:
    """Inject ComplianceGate exception at tick 50 and verify zero trades execute on tick 50."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    clients = load_clients(DATA_DIR / "sample_clients.json")[:10]
    market = load_market_data(DATA_DIR / "sample_market.csv", assets=assets)
    clock = SimulationClock(market, warmup_ticks=60)

    result = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="inv-fail-closed",
        workers=1,
        max_ticks=80,
        output_dir=tmp_path,
        simulate_compliance_error_tick=50,
    )
    assert result.summary.fail_closed_events == 10
    assert result.summary.max_conservation_error == ZERO
    assert result.db_path is not None
    rows = PortfolioLedger.query_audit_db(result.db_path, run_id="inv-fail-closed", limit=2000)
    tick50_rows = [r for r in rows if r["tick"] == 50]
    tick50_blocks = [r for r in tick50_rows if r["final_outcome"] == "FAIL_CLOSED_BLOCK"]
    assert len({r["client_id"] for r in tick50_blocks}) == 10
    assert not any(r["final_outcome"] == "EXECUTED" for r in tick50_rows)
