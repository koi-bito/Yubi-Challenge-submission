"""Asset universe Pydantic models and schema definitions."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

AssetClass = Literal["equity", "sovereign_bond", "ig_credit", "hy_credit", "tbill_cash"]
CreditRating = Literal["AAA", "AA", "A", "BBB", "BB", "B", "NR"]
LiquidityTier = Literal["T0", "T1", "T2", "T3"]

CREDIT_RANK_MAP: dict[CreditRating, int] = {
    "AAA": 1,
    "AA": 2,
    "A": 3,
    "BBB": 4,
    "BB": 5,
    "B": 6,
    "NR": 0,
}

TIER_SETTLEMENT_DAYS: dict[LiquidityTier, int] = {
    "T0": 0,
    "T1": 1,
    "T2": 2,
    "T3": 3,
}

FIXED_INCOME_CLASSES: frozenset[AssetClass] = frozenset(
    {"sovereign_bond", "ig_credit", "hy_credit"}
)


class Asset(BaseModel):
    """Immutable metadata describing a tradeable instrument in the universe."""

    model_config = ConfigDict(frozen=True)

    ticker: str = Field(min_length=1, max_length=16)
    name: str = Field(min_length=1)
    asset_class: AssetClass
    duration_years: Decimal = Field(ge=Decimal("0"))
    credit_rating: CreditRating
    liquidity_tier: LiquidityTier
    settlement_days: int = Field(ge=0, le=5)
    spread_bps: Decimal = Field(ge=Decimal("0"), le=Decimal("500"))
    base_volatility: float = Field(gt=0.0, lt=5.0)

    @model_validator(mode="after")
    def _validate_domain_consistency(self) -> Asset:
        if self.ticker != self.ticker.strip().upper():
            object.__setattr__(self, "ticker", self.ticker.strip().upper())

        if self.asset_class in FIXED_INCOME_CLASSES and self.credit_rating == "NR":
            msg = f"Fixed-income asset {self.ticker} must specify a credit rating (got NR)."
            raise ValueError(msg)

        min_settle = TIER_SETTLEMENT_DAYS[self.liquidity_tier]
        if self.settlement_days < min_settle:
            msg = (
                f"Asset {self.ticker} settlement_days ({self.settlement_days}) cannot be less "
                f"than tier {self.liquidity_tier} minimum ({min_settle})."
            )
            raise ValueError(msg)
        return self

    @property
    def is_cash_equivalent(self) -> bool:
        """Return True if instrument behaves as a T-bill / cash equivalent."""
        return self.asset_class == "tbill_cash"

    @property
    def is_fixed_income(self) -> bool:
        """Return True if instrument carries fixed-income duration and credit attributes."""
        return self.asset_class in FIXED_INCOME_CLASSES

    @property
    def credit_rank(self) -> int:
        """Numeric credit rank (1=AAA ... 6=B, 0=NR for equity)."""
        return CREDIT_RANK_MAP[self.credit_rating]


class AssetUniverse(BaseModel):
    """Validated collection of tradeable instruments keyed by uppercase ticker."""

    model_config = ConfigDict(frozen=True)

    assets: dict[str, Asset]

    @model_validator(mode="after")
    def _validate_universe(self) -> AssetUniverse:
        if not self.assets:
            raise ValueError("AssetUniverse cannot be empty.")
        normalized: dict[str, Asset] = {}
        for key, asset in self.assets.items():
            norm_key = key.strip().upper()
            if norm_key != asset.ticker:
                msg = f"Universe key {norm_key!r} does not match asset.ticker {asset.ticker!r}."
                raise ValueError(msg)
            normalized[norm_key] = asset
        object.__setattr__(self, "assets", normalized)
        return self

    def tickers(self) -> tuple[str, ...]:
        """Return sorted tuple of tickers in the universe."""
        return tuple(sorted(self.assets.keys()))

    def get(self, ticker: str) -> Asset:
        """Return asset metadata or raise KeyError with helpful context."""
        key = ticker.strip().upper()
        if key not in self.assets:
            raise KeyError(f"Unknown ticker {key!r} not in asset universe.")
        return self.assets[key]
