"""Stateful Hypothesis property tests driving PortfolioLedger against a reference model."""

from __future__ import annotations

import shutil
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, initialize, invariant, rule

from agents.optimizer import propose_portfolio_batch
from assets.loader import load_asset_universe
from clients.models import ZERO, ClientProfile, quantize_cents, quantize_shares
from compliance.engine import compute_order_tx_cost, detect_drift, validate_batch
from compliance.loader import load_rules
from compliance.schemas import OrderSide, ProposedBatch, ProposedOrder
from ledger.store import PortfolioLedger, init_account_state

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
TEST_TICKERS = ("SPY", "QQQ", "IEF", "HYG", "SHV", "SGOV")


class LedgerReferenceMachine(RuleBasedStateMachine):
    """Drive propose, validate, fill, duplicate-replay, settle, checkpoint, crash, and resume."""

    committed_batches: Bundle[tuple[int, ProposedBatch, dict[str, Decimal | None]]] = Bundle(
        "committed_batches"
    )

    def __init__(self) -> None:
        super().__init__()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="hyp_ledger_"))
        self.db_path = self.tmp_dir / "stateful.db"
        self.assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
        self.rule_set = load_rules(DATA_DIR / "sample_rules.yaml")
        self.client = ClientProfile(
            client_id="HYP-001",
            name="Hypothesis Stateful Client",
            risk_band="moderate",
            horizon_years=Decimal("10.0"),
            liquidity_need_pct=Decimal("0.08"),
            max_settlement_days=2,
            initial_cash=Decimal("60000.00"),
            initial_holdings={"SPY": Decimal("200"), "IEF": Decimal("200")},
        )
        self.run_id = "hyp-stateful"
        self.prices: dict[str, Decimal | None] = {
            t: Decimal("100.00") for t in self.assets.tickers()
        }
        init_state = init_account_state(self.client, self.prices)
        self.ledger = PortfolioLedger(
            run_id=self.run_id,
            clients={self.client.client_id: self.client},
            initial_states={self.client.client_id: init_state},
            assets=self.assets,
            rules=self.rule_set,
            db_path=self.db_path,
        )

        # Independent simple reference model
        self.ref_tick = 0
        self.ref_settled_cash = self.client.initial_cash
        self.ref_holdings = dict(init_state.holdings)
        self.ref_cost_basis = dict(init_state.cost_basis)
        self.ref_pending: list[tuple[int, Decimal, str]] = []
        self.ref_realized_pnl = ZERO
        self.ref_tx_costs = ZERO
        self.ref_last_prices = dict(init_state.last_known_prices)
        self.ref_seen_keys: set[str] = set()
        self.ref_checkpoint: dict[str, Any] | None = None
        self.last_batch_tick: int = -1

    def teardown(self) -> None:
        self.ledger.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    @initialize()
    def init_noop(self) -> None:
        """Initial state is checked immediately by invariants."""

    def _snapshot_ref(self) -> dict[str, Any]:
        return {
            "tick": self.ref_tick,
            "settled_cash": self.ref_settled_cash,
            "holdings": dict(self.ref_holdings),
            "cost_basis": dict(self.ref_cost_basis),
            "pending": list(self.ref_pending),
            "realized_pnl": self.ref_realized_pnl,
            "tx_costs": self.ref_tx_costs,
            "last_prices": dict(self.ref_last_prices),
        }

    def _apply_ref_batch(self, batch: ProposedBatch) -> None:
        ordered = sorted(batch.orders, key=lambda o: (0 if o.side == "SELL" else 1, o.ticker))
        keys = [
            f"{self.run_id}:{batch.tick}:{batch.client_id}:{seq}:{o.side}:{o.ticker}"
            for seq, o in enumerate(ordered)
        ]
        if keys and any(k in self.ref_seen_keys for k in keys):
            return
        self.ref_seen_keys.update(keys)

        for o in ordered:
            asset = self.assets.get(o.ticker)
            px = self.prices[o.ticker]
            assert px is not None and px > ZERO
            notional = quantize_cents(o.quantity * px)
            tx = compute_order_tx_cost(notional, asset, self.rule_set)
            self.ref_tx_costs += tx
            if o.side == "SELL":
                held = self.ref_holdings[o.ticker]
                basis = self.ref_cost_basis[o.ticker]
                if o.quantity == held:
                    sold_basis = basis
                    self.ref_holdings.pop(o.ticker, None)
                    self.ref_cost_basis.pop(o.ticker, None)
                else:
                    sold_basis = quantize_cents((basis * o.quantity) / held)
                    self.ref_holdings[o.ticker] = quantize_shares(held - o.quantity)
                    self.ref_cost_basis[o.ticker] = basis - sold_basis
                net = notional - tx
                self.ref_realized_pnl += notional - sold_basis
                if asset.settlement_days == 0:
                    self.ref_settled_cash += net
                else:
                    self.ref_pending.append((batch.tick + asset.settlement_days, net, o.ticker))
            else:
                self.ref_settled_cash -= notional + tx
                self.ref_holdings[o.ticker] = quantize_shares(
                    self.ref_holdings.get(o.ticker, ZERO) + o.quantity
                )
                self.ref_cost_basis[o.ticker] = self.ref_cost_basis.get(o.ticker, ZERO) + notional

    @rule(
        target=committed_batches,
        order_specs=st.lists(
            st.tuples(
                st.sampled_from(TEST_TICKERS),
                st.sampled_from(["BUY", "SELL"]),
                st.integers(min_value=1, max_value=250),
            ),
            min_size=1,
            max_size=4,
        ),
    )
    def propose_and_execute_arbitrary(
        self, order_specs: list[tuple[str, str, int]]
    ) -> tuple[int, ProposedBatch, dict[str, Decimal | None]]:
        """Propose random (possibly invalid) order batch; verify atomic accept/reject semantics."""
        orders = tuple(
            ProposedOrder(
                ticker=tk,
                side="BUY" if side == "BUY" else "SELL",
                quantity=Decimal(str(qty)),
            )
            for tk, side, qty in order_specs
        )
        batch = ProposedBatch(
            client_id=self.client.client_id,
            tick=self.ref_tick,
            orders=orders,
        )
        cur_state = self.ledger.states[self.client.client_id]
        expected = validate_batch(
            self.client, cur_state, batch, self.prices, self.assets, self.rule_set
        )
        # Note: if a batch already succeeded on this tick, idempotency skips re-applying it
        ordered = sorted(batch.orders, key=lambda o: (0 if o.side == "SELL" else 1, o.ticker))
        keys = [
            f"{self.run_id}:{batch.tick}:{batch.client_id}:{seq}:{o.side}:{o.ticker}"
            for seq, o in enumerate(ordered)
        ]
        already_committed = bool(keys and any(k in self.ref_seen_keys for k in keys))

        new_state, _, ok = self.ledger.execute_batch(
            batch=batch,
            date_str=f"2024-01-{1 + (self.ref_tick % 28):02d}",
            market_prices=self.prices,
        )
        assert ok == expected.allowed
        if expected.allowed and not already_committed:
            self._apply_ref_batch(batch)
        else:
            assert new_state == cur_state
        return (self.ref_tick, batch, dict(self.prices))

    @rule(target=committed_batches)
    def propose_and_execute_optimizer(
        self,
    ) -> tuple[int, ProposedBatch, dict[str, Decimal | None]]:
        """Run the production optimizer proposal and execute through ComplianceGate + Ledger."""
        cur_state = self.ledger.states[self.client.client_id]
        drift = detect_drift(self.client, cur_state, self.prices, self.assets, self.rule_set)
        batch = propose_portfolio_batch(
            client=self.client,
            state=cur_state,
            drift_report=drift,
            market_prices=self.prices,
            signals_mom={t: 0.0 for t in self.assets.tickers()},
            signals_vol={t: self.assets.get(t).base_volatility for t in self.assets.tickers()},
            regime_scale=1.0,
            assets=self.assets,
            rules=self.rule_set,
        )
        ordered = sorted(batch.orders, key=lambda o: (0 if o.side == "SELL" else 1, o.ticker))
        keys = [
            f"{self.run_id}:{batch.tick}:{batch.client_id}:{seq}:{o.side}:{o.ticker}"
            for seq, o in enumerate(ordered)
        ]
        already_committed = bool(keys and any(k in self.ref_seen_keys for k in keys))
        _, _, ok = self.ledger.execute_batch(
            batch=batch,
            date_str=f"2024-01-{1 + (self.ref_tick % 28):02d}",
            market_prices=self.prices,
        )
        if ok and batch.orders and not already_committed:
            self._apply_ref_batch(batch)
        return (self.ref_tick, batch, dict(self.prices))

    @rule(entry=committed_batches)
    def replay_duplicate_batch(
        self, entry: tuple[int, ProposedBatch, dict[str, Decimal | None]]
    ) -> None:
        """Re-dispatching a still-committed batch must never double-fill or mutate cash/holdings."""
        _, batch, px_snap = entry
        if not batch.orders:
            return
        ordered = sorted(batch.orders, key=lambda o: (0 if o.side == "SELL" else 1, o.ticker))
        keys = [
            f"{self.run_id}:{batch.tick}:{batch.client_id}:{seq}:{o.side}:{o.ticker}"
            for seq, o in enumerate(ordered)
        ]
        if not any(k in self.ref_seen_keys for k in keys):
            # Post-checkpoint batch was intentionally rolled back on crash_and_resume.
            return
        before = self.ledger.states[self.client.client_id]
        after, tx, _ = self.ledger.execute_batch(
            batch=batch,
            date_str="2024-01-01",
            market_prices=px_snap,
        )
        assert tx == ZERO
        assert after.settled_cash == before.settled_cash
        assert after.holdings == before.holdings
        assert after.cumulative_tx_costs == before.cumulative_tx_costs

    @rule(
        spy_mult=st.floats(min_value=0.75, max_value=1.35),
        ief_mult=st.floats(min_value=0.85, max_value=1.15),
        halt_spy=st.booleans(),
    )
    def advance_tick_and_settle(self, spy_mult: float, ief_mult: float, halt_spy: bool) -> None:
        """Advance simulation tick, inject/clear halts, and settle matured T+N receivables."""
        self.ref_tick += 1
        base_spy = self.ref_last_prices.get("SPY", Decimal("100.00"))
        base_ief = self.ref_last_prices.get("IEF", Decimal("100.00"))
        new_spy = (base_spy * Decimal(f"{spy_mult:.4f}")).quantize(Decimal("0.0001"))
        new_ief = (base_ief * Decimal(f"{ief_mult:.4f}")).quantize(Decimal("0.0001"))

        self.prices["SPY"] = None if halt_spy else max(Decimal("1.0000"), new_spy)
        self.prices["IEF"] = max(Decimal("1.0000"), new_ief)
        self.ledger.advance_settlements(self.ref_tick, self.prices)

        for tk, px in self.prices.items():
            if px is not None and px > ZERO:
                self.ref_last_prices[tk] = px

        matured = ZERO
        remaining: list[tuple[int, Decimal, str]] = []
        for s_tick, amt, tk in self.ref_pending:
            if s_tick <= self.ref_tick:
                matured += amt
            else:
                remaining.append((s_tick, amt, tk))
        self.ref_settled_cash += matured
        self.ref_pending = remaining

    @rule()
    def save_checkpoint(self) -> None:
        """Persist checkpoint and record reference snapshot."""
        self.ledger.save_checkpoint(self.ref_tick, {self.client.client_id: ["100000.00"]})
        self.ref_checkpoint = self._snapshot_ref()

    @rule()
    def crash_and_resume(self) -> None:
        """Simulate abrupt crash and restore from last SQLite checkpoint."""
        if self.ref_checkpoint is None:
            return
        self.ledger.close()
        init_state = init_account_state(
            self.client, {t: Decimal("100.00") for t in self.assets.tickers()}
        )
        self.ledger = PortfolioLedger(
            run_id=self.run_id,
            clients={self.client.client_id: self.client},
            initial_states={self.client.client_id: init_state},
            assets=self.assets,
            rules=self.rule_set,
            db_path=self.db_path,
        )
        loaded = self.ledger.load_checkpoint()
        assert loaded is not None
        ckpt_tick, _ = loaded
        assert ckpt_tick == self.ref_checkpoint["tick"]

        # Roll reference state back to checkpoint and refresh seen_keys from DB
        self.ref_tick = self.ref_checkpoint["tick"]
        self.ref_settled_cash = self.ref_checkpoint["settled_cash"]
        self.ref_holdings = dict(self.ref_checkpoint["holdings"])
        self.ref_cost_basis = dict(self.ref_checkpoint["cost_basis"])
        self.ref_pending = list(self.ref_checkpoint["pending"])
        self.ref_realized_pnl = self.ref_checkpoint["realized_pnl"]
        self.ref_tx_costs = self.ref_checkpoint["tx_costs"]
        self.ref_last_prices = dict(self.ref_checkpoint["last_prices"])
        self.ref_seen_keys = set(self.ledger._seen_keys)

        # Ensure current prices reflect checkpoint last_known_prices cleanly
        self.prices = {
            t: self.ref_last_prices.get(t, Decimal("100.00")) for t in self.assets.tickers()
        }

    @invariant()
    def ledger_matches_reference_and_conserves_nav(self) -> None:
        """Verify exact Decimal parity with reference model and zero NAV discrepancy."""
        st_cur = self.ledger.states[self.client.client_id]
        assert st_cur.settled_cash >= ZERO
        assert st_cur.settled_cash == self.ref_settled_cash
        assert st_cur.holdings == self.ref_holdings
        assert all(q > ZERO for q in st_cur.holdings.values())
        assert st_cur.cost_basis == self.ref_cost_basis
        assert [(p.settle_tick, p.amount, p.ticker) for p in st_cur.pending_receivables] == (
            self.ref_pending
        )
        assert st_cur.realized_pnl == self.ref_realized_pnl
        assert st_cur.cumulative_tx_costs == self.ref_tx_costs
        assert st_cur.conservation_discrepancy(self.prices) == ZERO


_ = OrderSide
TestStatefulLedger = LedgerReferenceMachine.TestCase
TestStatefulLedger.settings = settings(max_examples=80, stateful_step_count=35, deadline=None)
