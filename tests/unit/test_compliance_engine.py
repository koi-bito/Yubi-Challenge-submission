"""Unit tests & Evaluation Set for declarative rules, batch validation, drift, and LangGraph."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from agents.pipeline import run_client_tick_pipeline
from agents.research import MarketSignals
from assets.loader import load_asset_universe
from assets.models import AssetUniverse
from clients.models import AccountState, ClientProfile
from compliance.engine import detect_drift, validate_batch
from compliance.loader import load_rules
from compliance.models import RuleSet
from compliance.schemas import ProposedBatch, ProposedOrder
from ledger.store import init_account_state

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


@pytest.fixture(scope="module")
def universe() -> AssetUniverse:
    return load_asset_universe(DATA_DIR / "sample_assets.yaml")


@pytest.fixture(scope="module")
def rules() -> RuleSet:
    return load_rules(DATA_DIR / "sample_rules.yaml")


@pytest.fixture(scope="module")
def flat_prices(universe: AssetUniverse) -> dict[str, Decimal | None]:
    return {t: Decimal("100.00") for t in universe.tickers()}


def _make_client(
    client_id: str = "CLT-TEST",
    risk_band: str = "moderate",
    horizon_years: str = "10.0",
    liquidity_need_pct: str = "0.08",
    max_settlement_days: int = 2,
    initial_cash: str = "20000.00",
    initial_holdings: dict[str, Decimal] | None = None,
) -> ClientProfile:
    return ClientProfile(
        client_id=client_id,
        name="Test Client",
        risk_band=risk_band,
        horizon_years=Decimal(horizon_years),
        liquidity_need_pct=Decimal(liquidity_need_pct),
        max_settlement_days=max_settlement_days,
        initial_cash=Decimal(initial_cash),
        initial_holdings=initial_holdings or {},
    )


def test_atomic_batch_blocks_joint_cash_overdraw(
    universe: AssetUniverse,
    rules: RuleSet,
    flat_prices: dict[str, Decimal | None],
) -> None:
    """Two buys ($6k + $6k) individually fit $8k cash, but atomic batch validation must block."""
    client = _make_client(
        risk_band="growth",
        initial_cash="8000.00",
        initial_holdings={"IEF": Decimal("920")},  # total NAV = 100k
    )
    state = init_account_state(client, flat_prices)
    batch = ProposedBatch(
        client_id=client.client_id,
        tick=1,
        orders=(
            ProposedOrder(ticker="SPY", side="BUY", quantity=Decimal("60")),  # $6,000
            ProposedOrder(ticker="QQQ", side="BUY", quantity=Decimal("60")),  # $6,000
        ),
    )
    verdict = validate_batch(client, state, batch, flat_prices, universe, rules)
    assert not verdict.allowed
    assert "R01_NO_NEGATIVE_CASH" in verdict.rule_ids


def test_passive_drift_flags_and_blocks_hold(
    universe: AssetUniverse,
    rules: RuleSet,
    flat_prices: dict[str, Decimal | None],
) -> None:
    """Market rally pushes moderate client to 63% equities (cap 55%); HOLD must be blocked."""
    client = _make_client(
        risk_band="moderate",
        initial_cash="37000.00",
        initial_holdings={"SPY": Decimal("250"), "QQQ": Decimal("250"), "IEF": Decimal("130")},
    )
    state = init_account_state(client, flat_prices)

    # Equities jump +40% -> equity weight rises above 55% cap passively
    rallied_prices = dict(flat_prices)
    rallied_prices["SPY"] = Decimal("140.00")
    rallied_prices["QQQ"] = Decimal("140.00")

    drift = detect_drift(client, state, rallied_prices, universe, rules)
    assert not drift.is_compliant
    assert drift.has_remediable_breach
    assert any(v.rule_id == "R04_MAX_EQUITY_PCT" for v in drift.violations)

    hold_batch = ProposedBatch(client_id=client.client_id, tick=1, orders=())
    verdict = validate_batch(client, state, hold_batch, rallied_prices, universe, rules)
    assert not verdict.allowed
    assert "R_DRIFT_UNREMEDIATED" in verdict.rule_ids


def test_breach_reducing_sell_is_allowed(
    universe: AssetUniverse,
    rules: RuleSet,
    flat_prices: dict[str, Decimal | None],
) -> None:
    """Client holds 35% of SPY (cap 28%); selling down to 30% must be allowed."""
    client = _make_client(
        risk_band="moderate",
        initial_cash="45000.00",
        initial_holdings={"SPY": Decimal("350"), "IEF": Decimal("200")},
    )
    state = init_account_state(client, flat_prices)
    drift = detect_drift(client, state, flat_prices, universe, rules)
    assert any(v.rule_id == "R06_MAX_SINGLE_ASSET_PCT" for v in drift.violations)

    # Sell 50 SPY -> weight drops from 35% to ~30% (still > 28% cap, but strictly reduced)
    partial_sell = ProposedBatch(
        client_id=client.client_id,
        tick=1,
        orders=(ProposedOrder(ticker="SPY", side="SELL", quantity=Decimal("50")),),
        is_remediation=True,
    )
    verdict = validate_batch(client, state, partial_sell, flat_prices, universe, rules)
    assert verdict.allowed
    assert verdict.breach_reducing_override


def test_breach_reducing_sell_cannot_open_new_violation(
    universe: AssetUniverse,
    rules: RuleSet,
    flat_prices: dict[str, Decimal | None],
) -> None:
    """Remediation sell of SPY paired with ineligible HYG buy must still be blocked."""
    client = _make_client(
        risk_band="conservative",
        initial_cash="50000.00",
        initial_holdings={"SPY": Decimal("350"), "SHY": Decimal("150")},
    )
    state = init_account_state(client, flat_prices)
    bad_combo = ProposedBatch(
        client_id=client.client_id,
        tick=1,
        orders=(
            ProposedOrder(ticker="SPY", side="SELL", quantity=Decimal("150")),
            ProposedOrder(ticker="HYG", side="BUY", quantity=Decimal("100")),
        ),
        is_remediation=True,
    )
    verdict = validate_batch(client, state, bad_combo, flat_prices, universe, rules)
    assert not verdict.allowed
    assert any("R08" in rid or "R09" in rid for rid in verdict.rule_ids)


def test_tier1_remediation_supersedes_tier2_turnover_cap(
    universe: AssetUniverse,
    rules: RuleSet,
    flat_prices: dict[str, Decimal | None],
) -> None:
    """High-turnover discretionary trade is blocked, but high-turnover remediation passes."""
    client = _make_client(
        risk_band="ultra_conservative",
        horizon_years="2.0",
        liquidity_need_pct="0.20",
        max_settlement_days=1,
        initial_cash="60000.00",
        initial_holdings={"SPY": Decimal("400")},  # 40% equity >> 10% cap -> passive breach
    )
    state = init_account_state(client, flat_prices)

    # Selling 350 SPY = 35% NAV turnover (> 15% R10 daily turnover cap)
    remediation_batch = ProposedBatch(
        client_id=client.client_id,
        tick=1,
        orders=(ProposedOrder(ticker="SPY", side="SELL", quantity=Decimal("350")),),
        is_remediation=True,
    )
    verdict = validate_batch(client, state, remediation_batch, flat_prices, universe, rules)
    assert verdict.allowed

    # Now start compliant and try discretionary >15% turnover -> R10 must block
    clean_client = _make_client(
        risk_band="growth",
        initial_cash="80000.00",
        initial_holdings={"SHY": Decimal("200")},
    )
    clean_state = init_account_state(clean_client, flat_prices)
    churn_batch = ProposedBatch(
        client_id=clean_client.client_id,
        tick=1,
        orders=(ProposedOrder(ticker="IEF", side="BUY", quantity=Decimal("250")),),  # 25% turnover
    )
    churn_verdict = validate_batch(
        clean_client, clean_state, churn_batch, flat_prices, universe, rules
    )
    assert not churn_verdict.allowed
    assert "R10_DAILY_TURNOVER_CAP" in churn_verdict.rule_ids


def test_fail_closed_on_compliance_exception(
    universe: AssetUniverse,
    rules: RuleSet,
    flat_prices: dict[str, Decimal | None],
) -> None:
    """If ComplianceGate throws mid-run, pipeline fails closed with zero trades executed."""
    client = _make_client(risk_band="growth", initial_cash="100000.00")
    state = init_account_state(client, flat_prices)
    signals = MarketSignals(
        tick=0,
        date="2024-04-01",
        asset_momentum={t: 0.5 for t in universe.tickers()},
        asset_volatility={t: universe.get(t).base_volatility for t in universe.tickers()},
        regime_risk_scale=1.0,
    )
    batch, recs, override, _ = run_client_tick_pipeline(
        client=client,
        account_state=state,
        market_prices=flat_prices,
        signals=signals,
        assets=universe,
        rules=rules,
        tick=0,
        date_str="2024-04-01",
        run_id="test-fail-closed",
        simulate_compliance_error=True,
    )
    assert len(batch.orders) == 0
    assert override == "FAIL_CLOSED_BLOCK"
    assert any(r.final_outcome == "FAIL_CLOSED_BLOCK" for r in recs)


def test_halted_ticker_blocks_trades(
    universe: AssetUniverse,
    rules: RuleSet,
    flat_prices: dict[str, Decimal | None],
) -> None:
    """Trading a ticker with None/halted price must fail Tier 0 R03_ZERO_PRICE_HALT_GUARD."""
    client = _make_client(risk_band="growth", initial_cash="50000.00")
    state = init_account_state(client, flat_prices)
    halted = dict(flat_prices)
    halted["SPY"] = None

    batch = ProposedBatch(
        client_id=client.client_id,
        tick=2,
        orders=(ProposedOrder(ticker="SPY", side="BUY", quantity=Decimal("10")),),
    )
    verdict = validate_batch(client, state, batch, halted, universe, rules)
    assert not verdict.allowed
    assert "R03_ZERO_PRICE_HALT_GUARD" in verdict.rule_ids


@pytest.mark.parametrize(
    ("case_name", "band", "cash", "holdings", "orders", "expected_allow"),
    [
        (
            "valid_cons_tbill_buy",
            "conservative",
            "50000",
            {},
            [("SHV", "BUY", "100")],
            True,
        ),
        ("short_sell_blocked", "growth", "50000", {}, [("SPY", "SELL", "5")], False),
        (
            "self_cross_blocked",
            "growth",
            "50000",
            {"SPY": Decimal("20")},
            [("SPY", "BUY", "5"), ("SPY", "SELL", "5")],
            False,
        ),
        ("horizon_duration_blocked", "conservative", "80000", {}, [("TLT", "BUY", "50")], False),
        ("credit_rank_blocked", "conservative", "80000", {}, [("LQD", "BUY", "50")], False),
        ("settlement_tier_blocked", "moderate", "80000", {}, [("HYG", "BUY", "50")], False),
        ("cash_floor_breach_blocked", "conservative", "90000", {}, [("SHY", "BUY", "850")], False),
        ("single_asset_cap_blocked", "moderate", "100000", {}, [("IEF", "BUY", "320")], False),
        ("equity_cap_blocked", "ultra_conservative", "100000", {}, [("SPY", "BUY", "150")], False),
        ("hy_cap_blocked", "moderate", "100000", {}, [("HYG", "BUY", "100")], False),
        ("valid_aggressive_hy", "aggressive", "100000", {}, [("HYG", "BUY", "100")], True),
        ("empty_compliant_hold", "moderate", "100000", {}, [], True),
    ],
)
def test_compliance_evaluation_set(
    case_name: str,
    band: str,
    cash: str,
    holdings: dict[str, Decimal],
    orders: list[tuple[str, str, str]],
    expected_allow: bool,
    universe: AssetUniverse,
    rules: RuleSet,
    flat_prices: dict[str, Decimal | None],
) -> None:
    """Fixed 12-scenario Compliance Evaluation Set: 0 wrongly-allowed, 0 wrongly-blocked."""
    client = _make_client(
        client_id=f"EVAL-{case_name}",
        risk_band=band,
        horizon_years="15.0" if band in {"growth", "aggressive"} else "5.0",
        max_settlement_days=3 if band in {"growth", "aggressive"} else 2,
        initial_cash=cash,
        initial_holdings=holdings,
    )
    state: AccountState = init_account_state(client, flat_prices)
    # Increase turnover cap when isolating single-asset boundary tests
    eval_rules = rules.model_copy(update={"max_daily_turnover_pct": Decimal("0.95")})
    batch = ProposedBatch(
        client_id=client.client_id,
        tick=1,
        orders=tuple(
            ProposedOrder(ticker=t, side=s, quantity=Decimal(q))  # type: ignore[arg-type]
            for t, s, q in orders
        ),
    )
    verdict = validate_batch(client, state, batch, flat_prices, universe, eval_rules)
    assert verdict.allowed is expected_allow, f"{case_name}: got {verdict}"


def test_detect_drift_exact_boundaries(
    universe: AssetUniverse,
    rules: RuleSet,
    flat_prices: dict[str, Decimal | None],
) -> None:
    """Verify zero settled cash, exact equity cap, and zero-qty holdings boundaries."""
    from clients.models import ZERO

    client = _make_client(
        client_id="BND-01",
        risk_band="moderate",
        horizon_years="10.0",
        liquidity_need_pct="0.08",
        max_settlement_days=2,
        initial_cash="0.00",
        initial_holdings={"SGOV": Decimal("450"), "SPY": Decimal("275"), "QQQ": Decimal("275")},
    )
    # Explicit zero-qty entry in holdings alongside exact 0.00 settled_cash and 55.00% equity
    state = AccountState(
        client_id=client.client_id,
        tick=1,
        settled_cash=ZERO,
        holdings={
            "SGOV": Decimal("450"),
            "SPY": Decimal("275"),
            "QQQ": Decimal("275"),
            "IEF": ZERO,
        },
        cost_basis={
            "SGOV": Decimal("45000"),
            "SPY": Decimal("27500"),
            "QQQ": Decimal("27500"),
        },
        initial_capital=Decimal("100000.00"),
        last_known_prices={t: Decimal("100.00") for t in universe.tickers()},
    )
    drift = detect_drift(client, state, flat_prices, universe, rules)
    assert drift.is_compliant
    assert drift.violations == ()
    assert "IEF" not in drift.metrics.asset_weights
