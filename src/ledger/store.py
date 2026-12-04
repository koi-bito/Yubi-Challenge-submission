"""Idempotent PortfolioLedger, T+N settlement tracking, SQLite WAL audit log, and checkpoints."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from assets.models import AssetUniverse
from clients.models import (
    ZERO,
    AccountState,
    ClientProfile,
    PendingSettlement,
    quantize_cents,
    quantize_shares,
)
from compliance.engine import compute_order_tx_cost, validate_batch
from compliance.models import RuleSet
from compliance.schemas import ProposedBatch, ProposedOrder
from ledger.models import AuditRecord


def make_order_idempotency_key(
    run_id: str,
    tick: int,
    client_id: str,
    seq: int,
    order: ProposedOrder,
) -> str:
    """Build deterministic idempotency key preventing duplicate fills on retry or resume."""
    return f"{run_id}:{tick}:{client_id}:{seq}:{order.side}:{order.ticker}"


def init_account_state(
    client: ClientProfile,
    tick0_prices: Mapping[str, Decimal | None],
) -> AccountState:
    """Create initial AccountState from ClientProfile and tick-0 market prices."""
    cost_basis: dict[str, Decimal] = {}
    holdings: dict[str, Decimal] = {}
    last_known: dict[str, Decimal] = {}

    for ticker, price in tick0_prices.items():
        if price is not None and price > ZERO:
            last_known[ticker] = price

    holdings_total = ZERO
    for ticker, qty in client.initial_holdings.items():
        if qty <= ZERO:
            continue
        px = tick0_prices.get(ticker)
        if px is None or px <= ZERO:
            raise ValueError(
                f"Client {client.client_id} initial holding {ticker} has invalid tick-0 price."
            )
        exact_val = qty * px
        holdings[ticker] = qty
        cost_basis[ticker] = exact_val
        holdings_total += exact_val

    initial_capital = client.initial_cash + holdings_total
    return AccountState(
        client_id=client.client_id,
        tick=0,
        settled_cash=client.initial_cash,
        holdings=holdings,
        cost_basis=cost_basis,
        pending_receivables=(),
        initial_capital=initial_capital,
        realized_pnl=ZERO,
        cumulative_tx_costs=ZERO,
        last_known_prices=last_known,
    )


class PortfolioLedger:
    """Single-writer coordinator ledger with idempotency keys, WAL SQLite audit, and snapshots."""

    def __init__(
        self,
        run_id: str,
        clients: Mapping[str, ClientProfile],
        initial_states: Mapping[str, AccountState],
        assets: AssetUniverse,
        rules: RuleSet,
        db_path: Path | None = None,
        jsonl_path: Path | None = None,
    ) -> None:
        self.run_id = run_id
        self.clients = dict(clients)
        self.states: dict[str, AccountState] = dict(initial_states)
        self.assets = assets
        self.rules = rules
        self.db_path = db_path
        self.jsonl_path = jsonl_path

        self._seen_keys: set[str] = set()
        self._audit_buffer: list[AuditRecord] = []
        self._conn: sqlite3.Connection | None = None

        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._init_schema(self._conn)
            self._load_existing_keys(self._conn)

        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                idem_key TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                tick INTEGER NOT NULL,
                client_id TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                event_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                tick INTEGER NOT NULL,
                date TEXT NOT NULL,
                client_id TEXT NOT NULL,
                proposing_agent TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                is_remediation INTEGER NOT NULL,
                proposed_orders_json TEXT NOT NULL,
                compliance_verdict TEXT NOT NULL,
                rules_triggered_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                idempotency_keys_json TEXT NOT NULL,
                tx_costs TEXT NOT NULL,
                final_outcome TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_client_tick
                ON audit_events (run_id, client_id, tick);
            CREATE INDEX IF NOT EXISTS idx_audit_verdict
                ON audit_events (run_id, compliance_verdict);
            CREATE TABLE IF NOT EXISTS checkpoints (
                run_id TEXT PRIMARY KEY,
                last_completed_tick INTEGER NOT NULL,
                states_json TEXT NOT NULL,
                nav_history_json TEXT NOT NULL
            );
            """
        )
        conn.commit()

    def _load_existing_keys(self, conn: sqlite3.Connection) -> None:
        cur = conn.execute("SELECT idem_key FROM idempotency_keys WHERE run_id = ?", (self.run_id,))
        for (key,) in cur.fetchall():
            self._seen_keys.add(str(key))

    def close(self) -> None:
        """Close SQLite connection cleanly."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def advance_settlements(
        self,
        tick: int,
        market_prices: Mapping[str, Decimal | None],
    ) -> None:
        """Advance tick and settle matured T+N cash receivables into settled_cash."""
        for cid, state in list(self.states.items()):
            settled_now = ZERO
            remaining: list[PendingSettlement] = []
            for p in state.pending_receivables:
                if p.settle_tick <= tick:
                    settled_now += p.amount
                else:
                    remaining.append(p)

            updated_prices = state.effective_prices(market_prices)
            self.states[cid] = state.model_copy(
                update={
                    "tick": tick,
                    "settled_cash": state.settled_cash + settled_now,
                    "pending_receivables": tuple(remaining),
                    "last_known_prices": updated_prices,
                }
            )

    def execute_batch(
        self,
        batch: ProposedBatch,
        date_str: str,
        market_prices: Mapping[str, Decimal | None],
        prior_audit_records: list[AuditRecord] | tuple[AuditRecord, ...] = (),
        final_outcome_override: str | None = None,
    ) -> tuple[AccountState, Decimal, bool]:
        """Validate, deduplicate via idempotency keys, execute atomically, and log audit trail.

        Returns (updated_state, tx_costs, executed_or_held_ok).
        """
        client = self.clients[batch.client_id]
        state = self.states[batch.client_id]

        # Defense-in-depth: re-verify compliance right at the ledger commit boundary
        verdict = validate_batch(client, state, batch, market_prices, self.assets, self.rules)
        if not verdict.allowed:
            fail_rec = AuditRecord(
                event_id=str(uuid.uuid4()),
                run_id=self.run_id,
                tick=batch.tick,
                date=date_str,
                client_id=batch.client_id,
                proposing_agent=batch.proposing_agent,
                attempt=99,
                is_remediation=batch.is_remediation,
                proposed_orders=tuple(
                    {"ticker": o.ticker, "side": o.side, "quantity": str(o.quantity)}
                    for o in batch.orders
                ),
                compliance_verdict="BLOCK",
                rules_triggered=verdict.rule_ids,
                reason=f"Ledger boundary guard rejected batch: {verdict.reason}",
                idempotency_keys=(),
                tx_costs=ZERO,
                final_outcome="FAIL_CLOSED_BLOCK",
            )
            self._persist_records([*prior_audit_records, fail_rec], new_keys=[])
            return (state, ZERO, False)

        # Deterministic sort matching compliance projection (SELLs before BUYs)
        ordered = sorted(batch.orders, key=lambda o: (0 if o.side == "SELL" else 1, o.ticker))
        candidate_keys = [
            make_order_idempotency_key(self.run_id, batch.tick, batch.client_id, seq, o)
            for seq, o in enumerate(ordered)
        ]

        # Idempotency duplicate check (blocks double-fills on concurrent retry or crash-resume)
        if candidate_keys and any(k in self._seen_keys for k in candidate_keys):
            dup_rec = AuditRecord(
                event_id=str(uuid.uuid4()),
                run_id=self.run_id,
                tick=batch.tick,
                date=date_str,
                client_id=batch.client_id,
                proposing_agent="ExecutionAgent",
                attempt=1,
                is_remediation=batch.is_remediation,
                proposed_orders=tuple(
                    {"ticker": o.ticker, "side": o.side, "quantity": str(o.quantity)}
                    for o in ordered
                ),
                compliance_verdict="ALLOW",
                rules_triggered=(),
                reason="Idempotency guard skipped already-committed order batch.",
                idempotency_keys=tuple(candidate_keys),
                tx_costs=ZERO,
                final_outcome="DUPLICATE_SKIPPED",
            )
            self._persist_records([dup_rec], new_keys=[])
            return (state, ZERO, True)

        if not ordered:
            outcome = "FALLBACK_HOLD" if final_outcome_override == "FALLBACK_HOLD" else "HOLD"
            hold_rec = AuditRecord(
                event_id=str(uuid.uuid4()),
                run_id=self.run_id,
                tick=batch.tick,
                date=date_str,
                client_id=batch.client_id,
                proposing_agent=batch.proposing_agent,
                attempt=1,
                is_remediation=batch.is_remediation,
                proposed_orders=(),
                compliance_verdict="ALLOW",
                rules_triggered=(),
                reason=verdict.reason,
                idempotency_keys=(),
                tx_costs=ZERO,
                final_outcome=outcome,  # type: ignore[arg-type]
            )
            self._persist_records([*prior_audit_records, hold_rec], new_keys=[])
            return (state, ZERO, True)

        # Apply exact Double-Entry Ledger Execution
        settled_cash = state.settled_cash
        holdings = dict(state.holdings)
        cost_basis = dict(state.cost_basis)
        pending = list(state.pending_receivables)
        realized_pnl = state.realized_pnl
        cumulative_tx_costs = state.cumulative_tx_costs
        batch_tx_costs = ZERO

        for order, idem_key in zip(ordered, candidate_keys, strict=True):
            asset = self.assets.get(order.ticker)
            raw_price = market_prices[order.ticker]
            assert raw_price is not None and raw_price > ZERO
            notional = quantize_cents(order.quantity * raw_price)
            tx_cost = compute_order_tx_cost(notional, asset, self.rules)
            batch_tx_costs += tx_cost

            if order.side == "SELL":
                held_qty = holdings[order.ticker]
                old_basis = cost_basis[order.ticker]
                if order.quantity == held_qty:
                    sold_basis = old_basis
                    holdings.pop(order.ticker, None)
                    cost_basis.pop(order.ticker, None)
                else:
                    sold_basis = quantize_cents((old_basis * order.quantity) / held_qty)
                    holdings[order.ticker] = quantize_shares(held_qty - order.quantity)
                    cost_basis[order.ticker] = old_basis - sold_basis

                net_proceeds = notional - tx_cost
                realized_pnl += notional - sold_basis
                cumulative_tx_costs += tx_cost
                if asset.settlement_days == 0:
                    settled_cash += net_proceeds
                else:
                    pending.append(
                        PendingSettlement(
                            settle_tick=batch.tick + asset.settlement_days,
                            amount=net_proceeds,
                            ticker=order.ticker,
                            idempotency_key=idem_key,
                        )
                    )
            else:
                settled_cash -= notional + tx_cost
                cumulative_tx_costs += tx_cost
                holdings[order.ticker] = quantize_shares(
                    holdings.get(order.ticker, ZERO) + order.quantity
                )
                cost_basis[order.ticker] = cost_basis.get(order.ticker, ZERO) + notional

        new_state = AccountState(
            client_id=batch.client_id,
            tick=batch.tick,
            settled_cash=settled_cash,
            holdings=holdings,
            cost_basis=cost_basis,
            pending_receivables=tuple(pending),
            initial_capital=state.initial_capital,
            realized_pnl=realized_pnl,
            cumulative_tx_costs=cumulative_tx_costs,
            last_known_prices=state.effective_prices(market_prices),
        )

        # Ledger Conservation Invariant Assertion
        discrepancy = abs(new_state.conservation_discrepancy(market_prices))
        if discrepancy != ZERO:
            raise AssertionError(
                f"Ledger conservation violated for {batch.client_id} tick {batch.tick}: "
                f"discrepancy={discrepancy}"
            )

        self.states[batch.client_id] = new_state
        exec_outcome = (
            "FALLBACK_REMEDIATION"
            if final_outcome_override == "FALLBACK_REMEDIATION"
            else "EXECUTED"
        )
        exec_rec = AuditRecord(
            event_id=str(uuid.uuid4()),
            run_id=self.run_id,
            tick=batch.tick,
            date=date_str,
            client_id=batch.client_id,
            proposing_agent="ExecutionAgent",
            attempt=1,
            is_remediation=batch.is_remediation,
            proposed_orders=tuple(
                {
                    "ticker": o.ticker,
                    "side": o.side,
                    "quantity": str(o.quantity),
                    "reason": o.reason,
                }
                for o in ordered
            ),
            compliance_verdict="ALLOW",
            rules_triggered=(),
            reason=verdict.reason,
            idempotency_keys=tuple(candidate_keys),
            tx_costs=batch_tx_costs,
            final_outcome=exec_outcome,  # type: ignore[arg-type]
        )
        self._persist_records([*prior_audit_records, exec_rec], new_keys=candidate_keys)
        return (new_state, batch_tx_costs, True)

    def _persist_records(
        self,
        records: list[AuditRecord],
        new_keys: list[str],
    ) -> None:
        self._seen_keys.update(new_keys)
        self._audit_buffer.extend(records)

        if self._conn is not None:
            with self._conn:
                for k in new_keys:
                    parts = k.split(":", 4)
                    tick_i = int(parts[1])
                    cid = parts[2]
                    self._conn.execute(
                        "INSERT INTO idempotency_keys (idem_key, run_id, tick, client_id) "
                        "VALUES (?, ?, ?, ?)",
                        (k, self.run_id, tick_i, cid),
                    )
                for rec in records:
                    self._conn.execute(
                        """
                        INSERT INTO audit_events (
                            event_id, run_id, tick, date, client_id, proposing_agent,
                            attempt, is_remediation, proposed_orders_json, compliance_verdict,
                            rules_triggered_json, reason, idempotency_keys_json,
                            tx_costs, final_outcome
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.event_id,
                            rec.run_id,
                            rec.tick,
                            rec.date,
                            rec.client_id,
                            rec.proposing_agent,
                            rec.attempt,
                            1 if rec.is_remediation else 0,
                            json.dumps(list(rec.proposed_orders)),
                            rec.compliance_verdict,
                            json.dumps(list(rec.rules_triggered)),
                            rec.reason,
                            json.dumps(list(rec.idempotency_keys)),
                            str(rec.tx_costs),
                            rec.final_outcome,
                        ),
                    )

        if self.jsonl_path is not None and records:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(rec.model_dump_json() + "\n")

    def save_checkpoint(self, tick: int, nav_history: dict[str, list[str]]) -> None:
        """Persist atomic simulation checkpoint for crash-resumability."""
        if self._conn is None:
            return
        states_payload = {cid: st.model_dump(mode="json") for cid, st in self.states.items()}
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO checkpoints (run_id, last_completed_tick, states_json, nav_history_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    last_completed_tick = excluded.last_completed_tick,
                    states_json = excluded.states_json,
                    nav_history_json = excluded.nav_history_json
                """,
                (self.run_id, tick, json.dumps(states_payload), json.dumps(nav_history)),
            )

    def load_checkpoint(self) -> tuple[int, dict[str, list[str]]] | None:
        """Restore checkpointed AccountStates and NAV history if present for run_id."""
        if self._conn is None:
            return None
        cur = self._conn.execute(
            "SELECT last_completed_tick, states_json, nav_history_json "
            "FROM checkpoints WHERE run_id = ?",
            (self.run_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        last_tick = int(row[0])
        raw_states: dict[str, Any] = json.loads(str(row[1]))
        nav_hist: dict[str, list[str]] = json.loads(str(row[2]))
        # Roll back any uncommitted post-checkpoint audit/idempotency writes so replay from
        # last_tick + 1 produces zero lost trades while tick <= last_tick keys block double-fills.
        with self._conn:
            self._conn.execute(
                "DELETE FROM idempotency_keys WHERE run_id = ? AND tick > ?",
                (self.run_id, last_tick),
            )
            self._conn.execute(
                "DELETE FROM audit_events WHERE run_id = ? AND tick > ?",
                (self.run_id, last_tick),
            )
        self.states = {cid: AccountState.model_validate(val) for cid, val in raw_states.items()}
        self._seen_keys.clear()
        self._load_existing_keys(self._conn)
        return (last_tick, nav_hist)

    @property
    def audit_records(self) -> tuple[AuditRecord, ...]:
        """Return in-memory audit records captured during this run."""
        return tuple(self._audit_buffer)

    @staticmethod
    def query_audit_db(
        db_path: Path,
        run_id: str | None = None,
        client_id: str | None = None,
        verdict: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query persisted SQLite audit log for live defense inspection."""
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            clauses: list[str] = []
            params: list[Any] = []
            if run_id is not None:
                clauses.append("run_id = ?")
                params.append(run_id)
            if client_id is not None:
                clauses.append("client_id = ?")
                params.append(client_id)
            if verdict is not None:
                clauses.append("compliance_verdict = ?")
                params.append(verdict)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            sql = f"SELECT * FROM audit_events {where} ORDER BY tick ASC, attempt ASC LIMIT ?"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
