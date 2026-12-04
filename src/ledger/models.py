"""Audit event schemas for trade compliance and execution traceability."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from clients.models import ZERO

AuditOutcome = Literal[
    "EXECUTED",
    "HOLD",
    "BLOCKED_RETRY",
    "FALLBACK_HOLD",
    "FALLBACK_REMEDIATION",
    "FAIL_CLOSED_BLOCK",
    "DUPLICATE_SKIPPED",
]


class AuditRecord(BaseModel):
    """Persistent audit trail entry linking client, tick, rules, idempotency, and outcome."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    run_id: str
    tick: int
    date: str
    client_id: str
    proposing_agent: str
    attempt: int
    is_remediation: bool
    proposed_orders: tuple[dict[str, str], ...]
    compliance_verdict: Literal["ALLOW", "BLOCK"]
    rules_triggered: tuple[str, ...]
    reason: str
    idempotency_keys: tuple[str, ...]
    tx_costs: Decimal = ZERO
    final_outcome: AuditOutcome
