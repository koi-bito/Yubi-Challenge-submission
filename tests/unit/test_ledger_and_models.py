"""Unit tests for PortfolioLedger accounting conservation, settlements, and idempotency."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from assets.loader import load_asset_universe
from clients.models import ZERO, ClientProfile
from compliance.loader import load_rules
from compliance.schemas import ProposedBatch, ProposedOrder
from ledger.store import PortfolioLedger, init_account_state

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def test_ledger_conservation_and_idempotency(tmp_path: Path) -> None:
    """Verify exact Decimal NAV conservation across T+1 settlement and duplicate-key skip."""
    universe = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    prices_t0: dict[str, Decimal | None] = {t: Decimal("100.00") for t in universe.tickers()}

    client = ClientProfile(
        client_id="CLT-LEDGER",
        name="Ledger Test",
        risk_band="growth",
        horizon_years=Decimal("10.0"),
        liquidity_need_pct=Decimal("0.05"),
        max_settlement_days=3,
        initial_cash=Decimal("100000.00"),
        initial_holdings={},
    )
    init_state = init_account_state(client, prices_t0)
    db_path = tmp_path / "ledger.db"
    ledger = PortfolioLedger(
        run_id="ledger-unit",
        clients={client.client_id: client},
        initial_states={client.client_id: init_state},
        assets=universe,
        rules=rules,
        db_path=db_path,
    )
    try:
        # Tick 0: Buy 100 SPY (T+1)
        buy_batch = ProposedBatch(
            client_id=client.client_id,
            tick=0,
            orders=(ProposedOrder(ticker="SPY", side="BUY", quantity=Decimal("100")),),
        )
        st0, tx0, ok0 = ledger.execute_batch(buy_batch, "2024-04-01", prices_t0)
        assert ok0
        assert tx0 > ZERO
        assert st0.conservation_discrepancy(prices_t0) == ZERO

        # Duplicate replay of exact same batch on tick 0 must NOT double-fill!
        st0_dup, tx_dup, ok_dup = ledger.execute_batch(buy_batch, "2024-04-01", prices_t0)
        assert ok_dup
        assert tx_dup == ZERO
        assert st0_dup.holdings["SPY"] == Decimal("100.000000")
        assert st0_dup.settled_cash == st0.settled_cash

        # Tick 1: Price rises to $110 -> Sell 40 SPY (T+1 pending receivable)
        prices_t1 = dict(prices_t0)
        prices_t1["SPY"] = Decimal("110.00")
        ledger.advance_settlements(1, prices_t1)
        sell_batch = ProposedBatch(
            client_id=client.client_id,
            tick=1,
            orders=(ProposedOrder(ticker="SPY", side="SELL", quantity=Decimal("40")),),
        )
        st1, _, ok1 = ledger.execute_batch(sell_batch, "2024-04-02", prices_t1)
        assert ok1
        assert st1.total_pending_receivables > ZERO
        assert st1.conservation_discrepancy(prices_t1) == ZERO

        # Tick 2: Pending receivable matures into settled_cash
        ledger.advance_settlements(2, prices_t1)
        st2 = ledger.states[client.client_id]
        assert st2.total_pending_receivables == ZERO
        assert st2.settled_cash > st1.settled_cash
        assert st2.conservation_discrepancy(prices_t1) == ZERO

        # Verify persistent audit DB can query executed records
        rows = PortfolioLedger.query_audit_db(db_path, run_id="ledger-unit")
        assert any(r["final_outcome"] == "DUPLICATE_SKIPPED" for r in rows)
    finally:
        ledger.close()
