"""Deterministic finite-state pipeline orchestrating Drift -> Construction -> Compliance -> Exec."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, TypedDict, cast

from agents.optimizer import (
    OptimizerConfig,
    build_minimal_remediation_batch,
    propose_portfolio_batch,
)
from agents.research import MarketSignals
from assets.models import AssetUniverse
from clients.models import ZERO, AccountState, ClientProfile
from compliance.engine import detect_drift, validate_batch
from compliance.models import RuleSet
from compliance.schemas import ComplianceVerdict, DriftReport, ProposedBatch
from ledger.models import AuditRecord


class ClientTickState(TypedDict):
    """Typed state flowing through the per-client tick state machine."""

    client: ClientProfile
    account_state: AccountState
    market_prices: dict[str, Decimal | None]
    signals: MarketSignals
    assets: AssetUniverse
    rules: RuleSet
    tick: int
    date_str: str
    run_id: str
    max_retries: int
    simulate_compliance_error: bool
    optimizer_config: OptimizerConfig

    drift_report: DriftReport | None
    proposed_batch: ProposedBatch | None
    verdict: ComplianceVerdict | None
    attempt: int
    fallback_used: bool
    fail_closed_error: str | None
    audit_records: list[AuditRecord]
    final_batch: ProposedBatch | None
    final_outcome_override: str | None
    max_projection_residual: float


def _drift_enrich_node(state: ClientTickState) -> dict[str, Any]:
    """Pre-Construction state enricher detecting passive drift and remediation constraints."""
    report = detect_drift(
        client=state["client"],
        state=state["account_state"],
        market_prices=state["market_prices"],
        assets=state["assets"],
        rules=state["rules"],
    )
    return {"drift_report": report}


def _construction_node(state: ClientTickState) -> dict[str, Any]:
    """Propose an atomic trade batch using constrained risk-budgeted target projection."""
    drift_report = state["drift_report"]
    assert drift_report is not None
    next_attempt = state["attempt"] + 1
    signals = state["signals"]
    batch = propose_portfolio_batch(
        client=state["client"],
        state=state["account_state"],
        drift_report=drift_report,
        market_prices=state["market_prices"],
        signals_mom=signals.asset_momentum,
        signals_vol=signals.asset_volatility,
        regime_scale=signals.regime_risk_scale,
        assets=state["assets"],
        rules=state["rules"],
        attempt=next_attempt,
        config=state["optimizer_config"],
        signals_cov=signals.asset_cov,
    )
    return {
        "proposed_batch": batch,
        "attempt": next_attempt,
        "max_projection_residual": max(state["max_projection_residual"], batch.projection_residual),
    }


def _compliance_gate_node(state: ClientTickState) -> dict[str, Any]:
    """Deterministic fail-closed Compliance Gate validating the atomic trade batch."""
    batch = state["proposed_batch"]
    assert batch is not None
    records = list(state["audit_records"])

    try:
        if state["simulate_compliance_error"]:
            raise RuntimeError("Injected ComplianceGate exception for fail-closed test.")
        verdict = validate_batch(
            client=state["client"],
            state=state["account_state"],
            batch=batch,
            market_prices=state["market_prices"],
            assets=state["assets"],
            rules=state["rules"],
        )
    except Exception as exc:
        err_msg = f"Fail-closed compliance halt on exception: {exc}"
        fail_verdict = ComplianceVerdict(
            allowed=False,
            rule_ids=("SYS_FAIL_CLOSED",),
            violations=(),
            reason=err_msg,
        )
        records.append(
            AuditRecord(
                event_id=str(uuid.uuid4()),
                run_id=state["run_id"],
                tick=state["tick"],
                date=state["date_str"],
                client_id=state["client"].client_id,
                proposing_agent="ComplianceGateAgent",
                attempt=state["attempt"],
                is_remediation=batch.is_remediation,
                proposed_orders=tuple(
                    {"ticker": o.ticker, "side": o.side, "quantity": str(o.quantity)}
                    for o in batch.orders
                ),
                compliance_verdict="BLOCK",
                rules_triggered=("SYS_FAIL_CLOSED",),
                reason=err_msg,
                idempotency_keys=(),
                tx_costs=ZERO,
                final_outcome="FAIL_CLOSED_BLOCK",
            )
        )
        return {
            "verdict": fail_verdict,
            "fail_closed_error": err_msg,
            "audit_records": records,
        }

    if not verdict.allowed:
        records.append(
            AuditRecord(
                event_id=str(uuid.uuid4()),
                run_id=state["run_id"],
                tick=state["tick"],
                date=state["date_str"],
                client_id=state["client"].client_id,
                proposing_agent=batch.proposing_agent,
                attempt=state["attempt"],
                is_remediation=batch.is_remediation,
                proposed_orders=tuple(
                    {"ticker": o.ticker, "side": o.side, "quantity": str(o.quantity)}
                    for o in batch.orders
                ),
                compliance_verdict="BLOCK",
                rules_triggered=verdict.rule_ids,
                reason=verdict.reason,
                idempotency_keys=(),
                tx_costs=ZERO,
                final_outcome="BLOCKED_RETRY",
            )
        )

    return {"verdict": verdict, "fail_closed_error": None, "audit_records": records}


def _fallback_remediation_node(state: ClientTickState) -> dict[str, Any]:
    """Deterministic fallback after bounded retries: minimal remediation sells or HOLD."""
    drift_report = state["drift_report"]
    assert drift_report is not None
    batch = build_minimal_remediation_batch(
        client=state["client"],
        state=state["account_state"],
        drift_report=drift_report,
        market_prices=state["market_prices"],
        assets=state["assets"],
        rules=state["rules"],
    )
    return {
        "proposed_batch": batch,
        "fallback_used": True,
        "attempt": state["attempt"] + 1,
    }


def _execution_prepare_node(state: ClientTickState) -> dict[str, Any]:
    """Package compliance-verified batch for single-coordinator ledger execution."""
    batch = state["proposed_batch"]
    assert batch is not None
    verdict = state["verdict"]
    assert verdict is not None and verdict.allowed

    override: str | None = None
    if state["fallback_used"]:
        override = "FALLBACK_REMEDIATION" if batch.orders else "FALLBACK_HOLD"
    max_res = max(state["max_projection_residual"], batch.projection_residual)
    if batch.projection_residual != max_res:
        batch = batch.model_copy(update={"projection_residual": max_res})
    return {"final_batch": batch, "final_outcome_override": override}


def _fail_closed_halt_node(state: ClientTickState) -> dict[str, Any]:
    """Fail-closed terminal node emitting empty zero-trade batch when compliance fails/halts."""
    empty_batch = ProposedBatch(
        client_id=state["client"].client_id,
        tick=state["tick"],
        orders=(),
        is_remediation=False,
        proposing_agent="ComplianceGateFailClosed",
        projection_residual=state["max_projection_residual"],
    )
    return {
        "final_batch": empty_batch,
        "final_outcome_override": "FAIL_CLOSED_BLOCK",
    }


def _route_after_compliance(state: ClientTickState) -> str:
    if state["fail_closed_error"] is not None:
        return "fail_closed_halt"
    verdict = state["verdict"]
    assert verdict is not None
    if verdict.allowed:
        return "execution_prepare"
    if state["fallback_used"]:
        return "fail_closed_halt"
    if state["attempt"] <= state["max_retries"]:
        return "construction"
    return "fallback_remediation"


def _execute_state_machine(init_state: ClientTickState) -> ClientTickState:
    """Execute deterministic Drift -> Construction -> Compliance Gate -> Execution transitions."""
    state: dict[str, Any] = dict(init_state)
    state.update(_drift_enrich_node(cast(ClientTickState, state)))
    next_node = "construction"

    while True:
        if next_node == "construction":
            state.update(_construction_node(cast(ClientTickState, state)))
            state.update(_compliance_gate_node(cast(ClientTickState, state)))
            next_node = _route_after_compliance(cast(ClientTickState, state))
        elif next_node == "fallback_remediation":
            state.update(_fallback_remediation_node(cast(ClientTickState, state)))
            state.update(_compliance_gate_node(cast(ClientTickState, state)))
            next_node = _route_after_compliance(cast(ClientTickState, state))
        elif next_node == "execution_prepare":
            state.update(_execution_prepare_node(cast(ClientTickState, state)))
            break
        elif next_node == "fail_closed_halt":
            state.update(_fail_closed_halt_node(cast(ClientTickState, state)))
            break
        else:  # pragma: no cover - defensive fail-closed guard
            state.update(_fail_closed_halt_node(cast(ClientTickState, state)))
            break

    return cast(ClientTickState, state)


def run_client_tick_pipeline(
    client: ClientProfile,
    account_state: AccountState,
    market_prices: Mapping[str, Decimal | None],
    signals: MarketSignals,
    assets: AssetUniverse,
    rules: RuleSet,
    tick: int,
    date_str: str,
    run_id: str,
    max_retries: int = 2,
    simulate_compliance_error: bool = False,
    optimizer_config: OptimizerConfig | None = None,
) -> tuple[ProposedBatch, list[AuditRecord], str | None, DriftReport]:
    """Run deterministic per-client tick pipeline for tick t."""
    init_state: ClientTickState = {
        "client": client,
        "account_state": account_state,
        "market_prices": dict(market_prices),
        "signals": signals,
        "assets": assets,
        "rules": rules,
        "tick": tick,
        "date_str": date_str,
        "run_id": run_id,
        "max_retries": max_retries,
        "simulate_compliance_error": simulate_compliance_error,
        "optimizer_config": optimizer_config or OptimizerConfig(),
        "drift_report": None,
        "proposed_batch": None,
        "verdict": None,
        "attempt": 0,
        "fallback_used": False,
        "fail_closed_error": None,
        "audit_records": [],
        "final_batch": None,
        "final_outcome_override": None,
        "max_projection_residual": 0.0,
    }
    final_state = _execute_state_machine(init_state)
    final_batch = final_state["final_batch"]
    assert final_batch is not None
    audit_records: list[AuditRecord] = final_state["audit_records"]
    outcome_override: str | None = final_state["final_outcome_override"]
    drift_report = final_state["drift_report"]
    assert drift_report is not None
    return (final_batch, audit_records, outcome_override, drift_report)
