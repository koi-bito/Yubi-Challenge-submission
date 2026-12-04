"""Structured schemas for trade proposals, drift reports, and compliance verdicts."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from clients.models import ZERO, quantize_shares

OrderSide = Literal["BUY", "SELL"]
RuleTier = Literal[0, 1, 2]


class ProposedOrder(BaseModel):
    """Single asset order proposed within a per-client tick batch."""

    model_config = ConfigDict(frozen=True)

    ticker: str = Field(min_length=1, max_length=16)
    side: OrderSide
    quantity: Decimal = Field(gt=ZERO)
    reason: str = Field(default="REBALANCE", min_length=1)

    @field_validator("ticker")
    @classmethod
    def _norm_ticker(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("quantity")
    @classmethod
    def _quantize_qty(cls, value: Decimal) -> Decimal:
        q = quantize_shares(value)
        if q <= ZERO:
            raise ValueError(f"Order quantity quantized to non-positive value: {value}")
        return q


class ProposedBatch(BaseModel):
    """Atomic set of orders proposed for a single client on a single simulation tick."""

    model_config = ConfigDict(frozen=True)

    client_id: str
    tick: int = Field(ge=0)
    orders: tuple[ProposedOrder, ...] = ()
    is_remediation: bool = False
    proposing_agent: str = "PortfolioConstructionAgent"
    projection_residual: float = 0.0


class RuleViolation(BaseModel):
    """Structured violation raised by batch validator or drift detector."""

    model_config = ConfigDict(frozen=True)

    rule_id: str
    tier: RuleTier
    metric_name: str
    current_value: Decimal
    limit_value: Decimal
    ticker: str | None = None
    message: str


class PortfolioMetrics(BaseModel):
    """Mark-to-market portfolio exposure metrics computed in Decimal precision."""

    model_config = ConfigDict(frozen=True)

    nav: Decimal
    settled_cash: Decimal
    effective_cash: Decimal
    liquid_reserve_pct: Decimal
    equity_pct: Decimal
    hy_credit_pct: Decimal
    portfolio_duration: Decimal
    asset_weights: dict[str, Decimal]


class RemediationConstraints(BaseModel):
    """Pre-Construction constraints injected when passive drift is detected."""

    model_config = ConfigDict(frozen=True)

    has_passive_breach: bool = False
    violations: tuple[RuleViolation, ...] = ()
    must_liquidate_tickers: tuple[str, ...] = ()
    forbidden_buy_tickers: tuple[str, ...] = ()
    max_equity_pct_cap: Decimal | None = None
    max_hy_credit_pct_cap: Decimal | None = None
    min_liquid_reserve_pct_floor: Decimal | None = None
    max_single_asset_pct_cap: Decimal | None = None
    max_portfolio_duration_cap: Decimal | None = None
    halted_breach_tickers: tuple[str, ...] = ()


class DriftReport(BaseModel):
    """Result of tick-level mark-to-market drift inspection."""

    model_config = ConfigDict(frozen=True)

    is_compliant: bool
    has_remediable_breach: bool
    metrics: PortfolioMetrics
    violations: tuple[RuleViolation, ...] = ()
    remediation: RemediationConstraints


class ComplianceVerdict(BaseModel):
    """Final deterministic verdict produced by the Compliance Gate."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    rule_ids: tuple[str, ...] = ()
    violations: tuple[RuleViolation, ...] = ()
    reason: str
    breach_reducing_override: bool = False
    turnover_pct: Decimal = ZERO
    projected_metrics: PortfolioMetrics | None = None
