"""Unit tests for Phase 2 cost-reduction mechanics: tolerance bands, min trade, netting."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from agents.optimizer import OptimizerConfig, net_batch_orders, propose_portfolio_batch
from assets.loader import load_asset_universe
from clients.models import ZERO, AccountState, ClientProfile
from compliance.engine import detect_drift, validate_batch
from compliance.loader import load_rules
from compliance.schemas import ProposedOrder

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def test_net_batch_orders_cancels_same_ticker_and_fungible_tbills() -> None:
    """Same-ticker opposing legs and SHV<->SGOV cash-equivalent swaps must net cleanly."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    prices: dict[str, Decimal | None] = {
        "SHV": Decimal("100.00"),
        "SGOV": Decimal("100.00"),
        "SPY": Decimal("100.00"),
    }
    orders = [
        ProposedOrder(ticker="SPY", side="BUY", quantity=Decimal("30.000000"), reason="REBALANCE"),
        ProposedOrder(ticker="SPY", side="SELL", quantity=Decimal("10.000000"), reason="REBALANCE"),
        ProposedOrder(ticker="SHV", side="SELL", quantity=Decimal("50.000000"), reason="REBALANCE"),
        ProposedOrder(ticker="SGOV", side="BUY", quantity=Decimal("20.000000"), reason="REBALANCE"),
    ]
    netted = net_batch_orders(
        orders=orders,
        market_prices=prices,
        assets=assets,
        must_liquidate=set(),
        min_trade_notional=Decimal("50.00"),
        is_remediation=False,
    )
    by_tk = {o.ticker: (o.side, o.quantity) for o in netted}
    assert by_tk["SPY"] == ("BUY", Decimal("20.000000"))
    assert "SGOV" not in by_tk
    assert by_tk["SHV"] == ("SELL", Decimal("30.000000"))


def test_remediation_bypasses_wide_bands_and_min_trade_pct() -> None:
    """Wide Phase 2 bands and min_trade_nav_pct must never suppress passive remediation."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    prices: dict[str, Decimal | None] = {t: Decimal("100.00") for t in assets.tickers()}

    client = ClientProfile(
        client_id="P2-REM",
        name="Remediation Override Client",
        risk_band="ultra_conservative",  # max_equity_pct = 0.10
        horizon_years=Decimal("2.0"),
        liquidity_need_pct=Decimal("0.20"),
        max_settlement_days=1,
        initial_cash=Decimal("25000.00"),
        initial_holdings={"SPY": Decimal("150.000000"), "SHY": Decimal("600.000000")},
    )
    state = AccountState(
        client_id=client.client_id,
        tick=5,
        settled_cash=Decimal("25000.00"),
        holdings={"SPY": Decimal("150.000000"), "SHY": Decimal("600.000000")},
        cost_basis={"SPY": Decimal("15000.00"), "SHY": Decimal("60000.00")},
        initial_capital=Decimal("100000.00"),
        last_known_prices={t: Decimal("100.00") for t in assets.tickers()},
    )
    drift = detect_drift(client, state, prices, assets, rules)
    assert not drift.is_compliant
    assert drift.has_remediable_breach

    cfg = OptimizerConfig(
        deadband_pct=Decimal("0.25"),
        min_trade_nav_pct=Decimal("0.10"),
        spread_band_multiplier=Decimal("100"),
        rebalance_to_edge_frac=Decimal("0.50"),
        enable_batch_netting=True,
    )
    batch = propose_portfolio_batch(
        client=client,
        state=state,
        drift_report=drift,
        market_prices=prices,
        signals_mom={t: 0.0 for t in assets.tickers()},
        signals_vol={t: assets.get(t).base_volatility for t in assets.tickers()},
        regime_scale=1.0,
        assets=assets,
        rules=rules,
        config=cfg,
    )
    assert batch.is_remediation
    assert any(o.ticker == "SPY" and o.side == "SELL" and o.quantity > ZERO for o in batch.orders)
    verdict = validate_batch(client, state, batch, prices, assets, rules)
    assert verdict.allowed


def test_excess_settled_cash_sweeps_to_tbill_when_noncash_in_band() -> None:
    """Idle settled cash above buffer must sweep into T0 T-bills even if non-cash is in band."""
    assets = load_asset_universe(DATA_DIR / "sample_assets.yaml")
    rules = load_rules(DATA_DIR / "sample_rules.yaml")
    prices: dict[str, Decimal | None] = {t: Decimal("100.00") for t in assets.tickers()}

    client = ClientProfile(
        client_id="P2-SWEEP",
        name="Cash Sweep Client",
        risk_band="ultra_conservative",
        horizon_years=Decimal("2.0"),
        liquidity_need_pct=Decimal("0.20"),
        max_settlement_days=1,
        initial_cash=Decimal("20000.00"),
        initial_holdings={
            "SPY": Decimal("50.000000"),
            "SHY": Decimal("320.000000"),
            "SGOV": Decimal("430.000000"),
        },
    )
    state = AccountState(
        client_id=client.client_id,
        tick=10,
        settled_cash=Decimal("20000.00"),
        holdings=dict(client.initial_holdings),
        cost_basis={t: q * Decimal("100.00") for t, q in client.initial_holdings.items()},
        initial_capital=Decimal("100000.00"),
        last_known_prices={t: Decimal("100.00") for t in assets.tickers()},
    )
    drift = detect_drift(client, state, prices, assets, rules)
    assert drift.is_compliant

    cfg = OptimizerConfig(
        deadband_pct=Decimal("0.15"),
        cash_sweep_band_pct=Decimal("0.02"),
        min_trade_nav_pct=Decimal("0.01"),
        enable_batch_netting=True,
        sweep_excess_cash_to_tbill=True,
    )
    batch = propose_portfolio_batch(
        client=client,
        state=state,
        drift_report=drift,
        market_prices=prices,
        signals_mom={t: 0.0 for t in assets.tickers()},
        signals_vol={t: assets.get(t).base_volatility for t in assets.tickers()},
        regime_scale=1.0,
        assets=assets,
        rules=rules,
        config=cfg,
    )
    assert not batch.is_remediation
    assert any(
        o.side == "BUY" and assets.get(o.ticker).is_cash_equivalent and o.quantity > ZERO
        for o in batch.orders
    )
    verdict = validate_batch(client, state, batch, prices, assets, rules)
    assert verdict.allowed
