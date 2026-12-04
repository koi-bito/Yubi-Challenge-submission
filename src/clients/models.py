"""Client suitability profile and immutable account state models."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from assets.models import AssetClass

CENT: Final[Decimal] = Decimal("0.01")
SHARE_QUANTUM: Final[Decimal] = Decimal("0.000001")
ZERO: Final[Decimal] = Decimal("0")


def quantize_cents(value: Decimal) -> Decimal:
    """Quantize a Decimal dollar amount to standard 2-decimal cent precision."""
    return value.quantize(CENT)


def quantize_shares(value: Decimal) -> Decimal:
    """Quantize a Decimal share count to 6 fractional decimals."""
    return value.quantize(SHARE_QUANTUM)


class ClientProfile(BaseModel):
    """Static suitability profile and starting account funding for one client."""

    model_config = ConfigDict(frozen=True)

    client_id: str = Field(min_length=1, max_length=32)
    name: str = Field(min_length=1)
    # Intentionally dynamic str so unseen risk bands passed via --rules load cleanly.
    risk_band: str = Field(min_length=1, max_length=64)
    horizon_years: Decimal = Field(gt=ZERO, le=Decimal("100"))
    liquidity_need_pct: Decimal = Field(ge=ZERO, le=Decimal("1"))
    max_settlement_days: int = Field(ge=0, le=5)
    initial_cash: Decimal = Field(ge=ZERO)
    initial_holdings: dict[str, Decimal] = Field(default_factory=dict)
    excluded_asset_classes: tuple[AssetClass, ...] = ()
    custom_max_equity_pct: Decimal | None = Field(default=None, ge=ZERO, le=Decimal("1"))

    @field_validator("risk_band")
    @classmethod
    def _normalize_risk_band(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("initial_holdings")
    @classmethod
    def _validate_holdings(cls, value: dict[str, Decimal]) -> dict[str, Decimal]:
        clean: dict[str, Decimal] = {}
        for ticker, qty in value.items():
            norm_ticker = ticker.strip().upper()
            if qty < ZERO:
                raise ValueError(f"Initial holding for {norm_ticker} cannot be negative: {qty}")
            q = quantize_shares(qty)
            if q > ZERO:
                clean[norm_ticker] = q
        return clean


class PendingSettlement(BaseModel):
    """Cash receivable from a completed sell awaiting T+N settlement."""

    model_config = ConfigDict(frozen=True)

    settle_tick: int = Field(ge=0)
    amount: Decimal = Field(gt=ZERO)
    ticker: str
    idempotency_key: str


class AccountState(BaseModel):
    """Point-in-time immutable account snapshot used by workers and ledger checks."""

    model_config = ConfigDict(frozen=True)

    client_id: str
    tick: int = Field(ge=0)
    settled_cash: Decimal
    holdings: dict[str, Decimal] = Field(default_factory=dict)
    cost_basis: dict[str, Decimal] = Field(default_factory=dict)
    pending_receivables: tuple[PendingSettlement, ...] = ()
    initial_capital: Decimal
    realized_pnl: Decimal = ZERO
    cumulative_tx_costs: Decimal = ZERO
    last_known_prices: dict[str, Decimal] = Field(default_factory=dict)

    @property
    def total_pending_receivables(self) -> Decimal:
        """Total unsettled cash proceeds queued to settle on future ticks."""
        return sum((item.amount for item in self.pending_receivables), ZERO)

    @property
    def effective_cash(self) -> Decimal:
        """Settled cash plus committed pending sell receivables."""
        return self.settled_cash + self.total_pending_receivables

    def effective_prices(self, market_prices: Mapping[str, Decimal | None]) -> dict[str, Decimal]:
        """Resolve current valid prices, falling back to last_known_prices if halted."""
        resolved: dict[str, Decimal] = dict(self.last_known_prices)
        for ticker, price in market_prices.items():
            norm = ticker.strip().upper()
            if price is not None and price > ZERO:
                resolved[norm] = price
        return resolved

    def holdings_market_value(self, market_prices: Mapping[str, Decimal | None]) -> Decimal:
        """Mark-to-market value of all share positions (unquantized sum for exact ledger)."""
        prices = self.effective_prices(market_prices)
        total = ZERO
        for ticker, qty in self.holdings.items():
            if qty > ZERO:
                if ticker not in prices:
                    raise KeyError(
                        f"Client {self.client_id} holds {ticker} with no valid or fallback price."
                    )
                total += qty * prices[ticker]
        return total

    def nav(self, market_prices: Mapping[str, Decimal | None]) -> Decimal:
        """Total Net Asset Value = settled_cash + pending_receivables + holdings_mtm."""
        return self.effective_cash + self.holdings_market_value(market_prices)

    def unrealized_pnl(self, market_prices: Mapping[str, Decimal | None]) -> Decimal:
        """Mark-to-market unrealized PnL across current holdings vs. cost basis."""
        prices = self.effective_prices(market_prices)
        total = ZERO
        for ticker, qty in self.holdings.items():
            if qty > ZERO:
                basis = self.cost_basis.get(ticker, ZERO)
                total += qty * prices[ticker] - basis
        return total

    def conservation_discrepancy(self, market_prices: Mapping[str, Decimal | None]) -> Decimal:
        """Return NAV - (initial_capital + realized + unrealized - tx_costs); must be 0."""
        expected_nav = (
            self.initial_capital
            + self.realized_pnl
            + self.unrealized_pnl(market_prices)
            - self.cumulative_tx_costs
        )
        return self.nav(market_prices) - expected_nav
