"""Declarative Pydantic models for suitability rules and rule hierarchy config."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SettledCashPolicy = Literal["settled_cash", "total_cash"]


class RiskBandRule(BaseModel):
    """Suitability limits for a single risk band."""

    model_config = ConfigDict(frozen=True)

    max_equity_pct: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    min_cash_pct: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    max_single_asset_pct: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    max_hy_credit_pct: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    max_duration_years: Decimal = Field(ge=Decimal("0"), le=Decimal("50"))
    max_portfolio_duration_years: Decimal = Field(ge=Decimal("0"), le=Decimal("50"))
    horizon_duration_multiplier: Decimal = Field(gt=Decimal("0"), le=Decimal("5"))
    max_credit_rank: int = Field(ge=1, le=6)
    max_settlement_days: int = Field(ge=0, le=5)

    @model_validator(mode="after")
    def _validate_consistency(self) -> RiskBandRule:
        if (
            self.max_portfolio_duration_years > self.max_duration_years
            and self.max_duration_years > 0
        ):
            msg = (
                f"max_portfolio_duration_years ({self.max_portfolio_duration_years}) should not "
                f"exceed single-instrument max_duration_years ({self.max_duration_years})."
            )
            raise ValueError(msg)
        return self


class RuleSet(BaseModel):
    """Full declarative suitability & execution policy configuration."""

    model_config = ConfigDict(frozen=True)

    version: str = Field(min_length=1)
    settled_cash_policy: SettledCashPolicy = "settled_cash"
    max_daily_turnover_pct: Decimal = Field(gt=Decimal("0"), le=Decimal("2"))
    commission_bps: Decimal = Field(default=Decimal("1.0"), ge=Decimal("0"), le=Decimal("100"))
    min_trade_notional: Decimal = Field(default=Decimal("50.00"), ge=Decimal("0"))
    remediation_buffer: Decimal = Field(
        default=Decimal("0.002"), ge=Decimal("0"), le=Decimal("0.05")
    )
    risk_bands: dict[str, RiskBandRule]

    @field_validator("risk_bands")
    @classmethod
    def _normalize_bands(cls, value: dict[str, RiskBandRule]) -> dict[str, RiskBandRule]:
        if not value:
            raise ValueError("RuleSet.risk_bands must contain at least one risk band.")
        return {k.strip().lower(): v for k, v in value.items()}

    def get_band(self, risk_band: str) -> RiskBandRule:
        """Fetch rule definition for a client's risk band, failing closed if unknown."""
        key = risk_band.strip().lower()
        if key not in self.risk_bands:
            known = ", ".join(sorted(self.risk_bands))
            raise KeyError(f"Unknown risk_band {key!r}; configured bands: [{known}]")
        return self.risk_bands[key]
