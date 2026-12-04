"""Pure-function compliance rule engine, batch validator, and tick-level drift detector."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from assets.models import Asset, AssetUniverse
from clients.models import (
    ZERO,
    AccountState,
    ClientProfile,
    PendingSettlement,
    quantize_cents,
    quantize_shares,
)
from compliance.models import RiskBandRule, RuleSet
from compliance.schemas import (
    ComplianceVerdict,
    DriftReport,
    PortfolioMetrics,
    ProposedBatch,
    ProposedOrder,
    RemediationConstraints,
    RuleViolation,
)

BPS_DIVISOR = Decimal("10000")
STRICT_EPS = Decimal("0.000001")


def _effective_equity_cap(client: ClientProfile, band: RiskBandRule) -> Decimal:
    if client.custom_max_equity_pct is not None:
        return min(band.max_equity_pct, client.custom_max_equity_pct)
    return band.max_equity_pct


def _effective_cash_floor(client: ClientProfile, band: RiskBandRule) -> Decimal:
    return max(band.min_cash_pct, client.liquidity_need_pct)


def _effective_duration_cap(client: ClientProfile, band: RiskBandRule) -> Decimal:
    return min(band.max_duration_years, client.horizon_years * band.horizon_duration_multiplier)


def _effective_settlement_cap(client: ClientProfile, band: RiskBandRule) -> int:
    return min(band.max_settlement_days, client.max_settlement_days)


def _is_tradable(ticker: str, market_prices: Mapping[str, Decimal | None]) -> bool:
    price = market_prices.get(ticker)
    return price is not None and price > ZERO


def _is_asset_ineligible(
    asset: Asset,
    client: ClientProfile,
    band: RiskBandRule,
) -> tuple[bool, str | None, str | None, Decimal, Decimal]:
    """Check instrument-level suitability; returns (ineligible, rule_id, message, val, limit)."""
    if asset.asset_class in client.excluded_asset_classes:
        return (
            True,
            "R08_EXCLUDED_ASSET_CLASS",
            f"Asset class {asset.asset_class} is excluded for client {client.client_id}.",
            Decimal("1"),
            ZERO,
        )

    if asset.is_fixed_income and asset.credit_rank > band.max_credit_rank:
        return (
            True,
            "R08_CREDIT_RATING_FLOOR",
            (
                f"{asset.ticker} credit rank {asset.credit_rank} ({asset.credit_rating}) "
                f"exceeds max {band.max_credit_rank}."
            ),
            Decimal(asset.credit_rank),
            Decimal(band.max_credit_rank),
        )

    max_inst_dur = _effective_duration_cap(client, band)
    if asset.is_fixed_income and asset.duration_years > max_inst_dur:
        return (
            True,
            "R07_HORIZON_DURATION_CAP",
            f"{asset.ticker} duration {asset.duration_years}y exceeds cap {max_inst_dur}y.",
            asset.duration_years,
            max_inst_dur,
        )

    max_settle = _effective_settlement_cap(client, band)
    if asset.settlement_days > max_settle:
        return (
            True,
            "R09_LIQUIDITY_SETTLEMENT_CAP",
            (
                f"{asset.ticker} settlement T+{asset.settlement_days} exceeds "
                f"client/band cap T+{max_settle}."
            ),
            Decimal(asset.settlement_days),
            Decimal(max_settle),
        )

    return (False, None, None, ZERO, ZERO)


def compute_portfolio_metrics(
    state: AccountState,
    market_prices: Mapping[str, Decimal | None],
    assets: AssetUniverse,
) -> PortfolioMetrics:
    """Compute mark-to-market portfolio exposures in exact Decimal precision."""
    prices = state.effective_prices(market_prices)
    nav = state.nav(market_prices)

    if nav <= ZERO:
        return PortfolioMetrics(
            nav=nav,
            settled_cash=state.settled_cash,
            effective_cash=state.effective_cash,
            liquid_reserve_pct=ZERO,
            equity_pct=ZERO,
            hy_credit_pct=ZERO,
            portfolio_duration=ZERO,
            asset_weights={},
        )

    asset_weights: dict[str, Decimal] = {}
    equity_val = ZERO
    hy_val = ZERO
    tbill_val = ZERO
    weighted_dur_num = ZERO

    for ticker, qty in state.holdings.items():
        if qty <= ZERO:
            continue
        asset = assets.get(ticker)
        pos_val = qty * prices[ticker]
        weight = pos_val / nav
        asset_weights[ticker] = weight
        if asset.asset_class == "equity":
            equity_val += pos_val
        elif asset.asset_class == "hy_credit":
            hy_val += pos_val
        elif asset.is_cash_equivalent:
            tbill_val += pos_val

        if asset.is_fixed_income:
            weighted_dur_num += pos_val * asset.duration_years

    return PortfolioMetrics(
        nav=nav,
        settled_cash=state.settled_cash,
        effective_cash=state.effective_cash,
        liquid_reserve_pct=(state.effective_cash + tbill_val) / nav,
        equity_pct=equity_val / nav,
        hy_credit_pct=hy_val / nav,
        portfolio_duration=weighted_dur_num / nav,
        asset_weights=asset_weights,
    )


def detect_drift(
    client: ClientProfile,
    state: AccountState,
    market_prices: Mapping[str, Decimal | None],
    assets: AssetUniverse,
    rules: RuleSet,
) -> DriftReport:
    """Detect passive compliance breaches at mark-to-market state before/after trades."""
    band = rules.get_band(client.risk_band)
    metrics = compute_portfolio_metrics(state, market_prices, assets)
    violations: list[RuleViolation] = []
    must_liquidate: set[str] = set()
    forbidden_buys: set[str] = set()
    halted_breach: set[str] = set()

    # Check Tier 0 solvency sanity
    cash_metric = (
        state.settled_cash if rules.settled_cash_policy == "settled_cash" else state.effective_cash
    )
    if cash_metric < ZERO:
        violations.append(
            RuleViolation(
                rule_id="R01_NO_NEGATIVE_CASH",
                tier=0,
                metric_name="cash",
                current_value=cash_metric,
                limit_value=ZERO,
                message=f"Negative cash balance detected: {cash_metric}.",
            )
        )

    # Identify all forbidden buy tickers for this client regardless of current holdings
    for ticker, asset in assets.assets.items():
        inelig, _, _, _, _ = _is_asset_ineligible(asset, client, band)
        if inelig:
            forbidden_buys.add(ticker)

    # Instrument-level suitability checks on held positions
    for ticker, qty in state.holdings.items():
        if qty <= ZERO:
            continue
        asset = assets.get(ticker)
        inelig, rule_id, msg, val, lim = _is_asset_ineligible(asset, client, band)
        if inelig and rule_id is not None and msg is not None:
            violations.append(
                RuleViolation(
                    rule_id=rule_id,
                    tier=1,
                    metric_name=rule_id.lower(),
                    current_value=val,
                    limit_value=lim,
                    ticker=ticker,
                    message=msg,
                )
            )
            if _is_tradable(ticker, market_prices):
                must_liquidate.add(ticker)
            else:
                halted_breach.add(ticker)

        if not asset.is_cash_equivalent:
            w = metrics.asset_weights.get(ticker, ZERO)
            if w > band.max_single_asset_pct + STRICT_EPS:
                violations.append(
                    RuleViolation(
                        rule_id="R06_MAX_SINGLE_ASSET_PCT",
                        tier=1,
                        metric_name=f"weight:{ticker}",
                        current_value=w,
                        limit_value=band.max_single_asset_pct,
                        ticker=ticker,
                        message=(
                            f"{ticker} weight {w:.4f} exceeds single-asset cap "
                            f"{band.max_single_asset_pct:.4f}."
                        ),
                    )
                )
                forbidden_buys.add(ticker)
                if not _is_tradable(ticker, market_prices):
                    halted_breach.add(ticker)

    # Portfolio-level Tier 1 constraints
    eq_cap = _effective_equity_cap(client, band)
    max_eq_target: Decimal | None = None
    if metrics.equity_pct > eq_cap + STRICT_EPS:
        violations.append(
            RuleViolation(
                rule_id="R04_MAX_EQUITY_PCT",
                tier=1,
                metric_name="equity_pct",
                current_value=metrics.equity_pct,
                limit_value=eq_cap,
                message=f"Equity weight {metrics.equity_pct:.4f} exceeds cap {eq_cap:.4f}.",
            )
        )
        max_eq_target = max(ZERO, eq_cap - rules.remediation_buffer)
        for t, a in assets.assets.items():
            if a.asset_class == "equity":
                forbidden_buys.add(t)

    hy_cap = band.max_hy_credit_pct
    max_hy_target: Decimal | None = None
    if metrics.hy_credit_pct > hy_cap + STRICT_EPS:
        violations.append(
            RuleViolation(
                rule_id="R08_MAX_HY_CREDIT_PCT",
                tier=1,
                metric_name="hy_credit_pct",
                current_value=metrics.hy_credit_pct,
                limit_value=hy_cap,
                message=f"HY credit weight {metrics.hy_credit_pct:.4f} exceeds cap {hy_cap:.4f}.",
            )
        )
        max_hy_target = max(ZERO, hy_cap - rules.remediation_buffer)
        for t, a in assets.assets.items():
            if a.asset_class == "hy_credit":
                forbidden_buys.add(t)

    cash_floor = _effective_cash_floor(client, band)
    min_cash_target: Decimal | None = None
    if metrics.liquid_reserve_pct + STRICT_EPS < cash_floor:
        violations.append(
            RuleViolation(
                rule_id="R05_MIN_LIQUID_RESERVE_PCT",
                tier=1,
                metric_name="liquid_reserve_pct",
                current_value=metrics.liquid_reserve_pct,
                limit_value=cash_floor,
                message=(
                    f"Liquid reserve {metrics.liquid_reserve_pct:.4f} below floor {cash_floor:.4f}."
                ),
            )
        )
        min_cash_target = min(Decimal("1"), cash_floor + rules.remediation_buffer)

    dur_cap = band.max_portfolio_duration_years
    max_dur_target: Decimal | None = None
    if metrics.portfolio_duration > dur_cap + STRICT_EPS:
        violations.append(
            RuleViolation(
                rule_id="R07_MAX_PORTFOLIO_DURATION",
                tier=1,
                metric_name="portfolio_duration",
                current_value=metrics.portfolio_duration,
                limit_value=dur_cap,
                message=(
                    f"Portfolio duration {metrics.portfolio_duration:.4f}y exceeds cap "
                    f"{dur_cap:.4f}y."
                ),
            )
        )
        max_dur_target = max(ZERO, dur_cap - Decimal("0.05"))

    # Determine whether at least one breaching exposure is currently tradable to remediate
    has_remediable = False
    if violations:
        if must_liquidate:
            has_remediable = True
        else:
            for v in violations:
                if v.ticker is not None:
                    if _is_tradable(v.ticker, market_prices):
                        has_remediable = True
                        break
                elif v.rule_id == "R04_MAX_EQUITY_PCT":
                    if any(
                        qty > ZERO
                        and assets.get(t).asset_class == "equity"
                        and _is_tradable(t, market_prices)
                        for t, qty in state.holdings.items()
                    ):
                        has_remediable = True
                        break
                elif v.rule_id == "R08_MAX_HY_CREDIT_PCT":
                    if any(
                        qty > ZERO
                        and assets.get(t).asset_class == "hy_credit"
                        and _is_tradable(t, market_prices)
                        for t, qty in state.holdings.items()
                    ):
                        has_remediable = True
                        break
                elif v.rule_id == "R07_MAX_PORTFOLIO_DURATION":
                    if any(
                        qty > ZERO
                        and assets.get(t).is_fixed_income
                        and _is_tradable(t, market_prices)
                        for t, qty in state.holdings.items()
                    ):
                        has_remediable = True
                        break
                elif v.rule_id == "R05_MIN_LIQUID_RESERVE_PCT" and any(
                    qty > ZERO
                    and not assets.get(t).is_cash_equivalent
                    and _is_tradable(t, market_prices)
                    for t, qty in state.holdings.items()
                ):
                    has_remediable = True
                    break

    has_breach = len(violations) > 0
    max_single_target = (
        max(ZERO, band.max_single_asset_pct - rules.remediation_buffer)
        if any(v.rule_id == "R06_MAX_SINGLE_ASSET_PCT" for v in violations)
        else None
    )

    return DriftReport(
        is_compliant=not has_breach,
        has_remediable_breach=has_remediable,
        metrics=metrics,
        violations=tuple(violations),
        remediation=RemediationConstraints(
            has_passive_breach=has_breach,
            violations=tuple(violations),
            must_liquidate_tickers=tuple(sorted(must_liquidate)),
            forbidden_buy_tickers=tuple(sorted(forbidden_buys)),
            max_equity_pct_cap=max_eq_target,
            max_hy_credit_pct_cap=max_hy_target,
            min_liquid_reserve_pct_floor=min_cash_target,
            max_single_asset_pct_cap=max_single_target,
            max_portfolio_duration_cap=max_dur_target,
            halted_breach_tickers=tuple(sorted(halted_breach)),
        ),
    )


def compute_order_tx_cost(
    notional: Decimal,
    asset: Asset,
    rules: RuleSet,
) -> Decimal:
    """Compute spread slippage + flat commission in cents."""
    total_bps = asset.spread_bps + rules.commission_bps
    return quantize_cents(notional * total_bps / BPS_DIVISOR)


def project_batch_state(
    state: AccountState,
    batch: ProposedBatch,
    market_prices: Mapping[str, Decimal | None],
    assets: AssetUniverse,
    rules: RuleSet,
) -> tuple[AccountState | None, Decimal, list[RuleViolation]]:
    """Project an atomic batch onto AccountState; return (projected, turnover, tier0_errors)."""
    tier0: list[RuleViolation] = []

    buy_tickers: set[str] = set()
    sell_tickers: set[str] = set()
    for order in batch.orders:
        if order.side == "BUY":
            buy_tickers.add(order.ticker)
        else:
            sell_tickers.add(order.ticker)

    self_cross = buy_tickers & sell_tickers
    if self_cross:
        for ticker in sorted(self_cross):
            tier0.append(
                RuleViolation(
                    rule_id="R00_INVALID_SELF_CROSS",
                    tier=0,
                    metric_name="self_cross",
                    current_value=Decimal("1"),
                    limit_value=ZERO,
                    ticker=ticker,
                    message=f"Batch both buys and sells {ticker} on tick {batch.tick}.",
                )
            )
        return (None, ZERO, tier0)

    # Validate tickers and live tradability before projection
    for order in batch.orders:
        if order.ticker not in assets.assets:
            tier0.append(
                RuleViolation(
                    rule_id="R03_UNKNOWN_ASSET",
                    tier=0,
                    metric_name="asset_exists",
                    current_value=ZERO,
                    limit_value=Decimal("1"),
                    ticker=order.ticker,
                    message=f"Unknown asset ticker {order.ticker!r}.",
                )
            )
        elif not _is_tradable(order.ticker, market_prices):
            tier0.append(
                RuleViolation(
                    rule_id="R03_ZERO_PRICE_HALT_GUARD",
                    tier=0,
                    metric_name="price",
                    current_value=ZERO,
                    limit_value=STRICT_EPS,
                    ticker=order.ticker,
                    message=f"Ticker {order.ticker} has missing/halted price on tick {batch.tick}.",
                )
            )
    if tier0:
        return (None, ZERO, tier0)

    settled_cash = state.settled_cash
    holdings = dict(state.holdings)
    cost_basis = dict(state.cost_basis)
    pending = list(state.pending_receivables)
    realized_pnl = state.realized_pnl
    cumulative_tx_costs = state.cumulative_tx_costs
    turnover_notional = ZERO

    # Deterministic order: process SELLs before BUYs so T0 sells free settled cash cleanly
    ordered = sorted(batch.orders, key=lambda o: 0 if o.side == "SELL" else 1)

    for seq, order in enumerate(ordered):
        asset = assets.get(order.ticker)
        raw_price = market_prices.get(order.ticker)
        assert raw_price is not None and raw_price > ZERO
        notional = quantize_cents(order.quantity * raw_price)
        tx_cost = compute_order_tx_cost(notional, asset, rules)
        turnover_notional += notional

        if order.side == "SELL":
            held_qty = holdings.get(order.ticker, ZERO)
            if order.quantity > held_qty:
                tier0.append(
                    RuleViolation(
                        rule_id="R02_NO_SHORT_SELLING",
                        tier=0,
                        metric_name=f"qty:{order.ticker}",
                        current_value=held_qty - order.quantity,
                        limit_value=ZERO,
                        ticker=order.ticker,
                        message=(
                            f"Cannot sell {order.quantity} shares of {order.ticker}; "
                            f"only {held_qty} held."
                        ),
                    )
                )
                return (None, turnover_notional, tier0)

            old_basis = cost_basis.get(order.ticker, ZERO)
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
                        idempotency_key=f"proj:{batch.tick}:{batch.client_id}:{seq}",
                    )
                )
        else:
            total_debit = notional + tx_cost
            settled_cash -= total_debit
            cumulative_tx_costs += tx_cost
            new_qty = quantize_shares(holdings.get(order.ticker, ZERO) + order.quantity)
            holdings[order.ticker] = new_qty
            cost_basis[order.ticker] = cost_basis.get(order.ticker, ZERO) + notional

    projected = AccountState(
        client_id=state.client_id,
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

    cash_to_check = (
        projected.settled_cash
        if rules.settled_cash_policy == "settled_cash"
        else projected.effective_cash
    )
    if cash_to_check < ZERO:
        tier0.append(
            RuleViolation(
                rule_id="R01_NO_NEGATIVE_CASH",
                tier=0,
                metric_name=rules.settled_cash_policy,
                current_value=cash_to_check,
                limit_value=ZERO,
                message=(f"Projected {rules.settled_cash_policy} ({cash_to_check}) is negative."),
            )
        )
        return (None, turnover_notional, tier0)

    return (projected, turnover_notional, tier0)


def _bought_matching_class(
    orders: tuple[ProposedOrder, ...],
    assets: AssetUniverse,
    asset_class: str,
) -> bool:
    return any(o.side == "BUY" and assets.get(o.ticker).asset_class == asset_class for o in orders)


def validate_batch(
    client: ClientProfile,
    state: AccountState,
    batch: ProposedBatch,
    market_prices: Mapping[str, Decimal | None],
    assets: AssetUniverse,
    rules: RuleSet,
) -> ComplianceVerdict:
    """Validate an atomic per-client tick batch with strict rule hierarchy & fail-closed safety."""
    band = rules.get_band(client.risk_band)
    pre_drift = detect_drift(client, state, market_prices, assets, rules)
    pre = pre_drift.metrics

    projected, turnover_notional, tier0_errors = project_batch_state(
        state, batch, market_prices, assets, rules
    )
    if tier0_errors or projected is None:
        return ComplianceVerdict(
            allowed=False,
            rule_ids=tuple(v.rule_id for v in tier0_errors),
            violations=tuple(tier0_errors),
            reason="; ".join(v.message for v in tier0_errors),
        )

    post = compute_portfolio_metrics(projected, market_prices, assets)
    turnover_pct = (turnover_notional / pre.nav) if pre.nav > ZERO else ZERO

    # Empty HOLD batch cannot pass if a remediable passive drift breach exists
    if not batch.orders:
        if pre_drift.has_remediable_breach:
            drift_v = RuleViolation(
                rule_id="R_DRIFT_UNREMEDIATED",
                tier=1,
                metric_name="passive_drift",
                current_value=Decimal(len(pre_drift.violations)),
                limit_value=ZERO,
                message=(
                    "Passive compliance breach requires same-tick remediation; HOLD rejected: "
                    + "; ".join(v.rule_id for v in pre_drift.violations)
                ),
            )
            return ComplianceVerdict(
                allowed=False,
                rule_ids=(drift_v.rule_id,),
                violations=(drift_v,),
                reason=drift_v.message,
                turnover_pct=ZERO,
                projected_metrics=post,
            )
        return ComplianceVerdict(
            allowed=True,
            reason="HOLD verified compliant.",
            turnover_pct=ZERO,
            projected_metrics=post,
        )

    tier1_violations: list[RuleViolation] = []
    breach_reducing_used = False
    bought_tickers = {o.ticker for o in batch.orders if o.side == "BUY"}

    # 1. Per-instrument eligibility & single-asset concentration
    for ticker, qty in projected.holdings.items():
        if qty <= ZERO:
            continue
        asset = assets.get(ticker)
        pre_qty = state.holdings.get(ticker, ZERO)

        inelig, rule_id, msg, val, lim = _is_asset_ineligible(asset, client, band)
        if inelig and rule_id is not None and msg is not None:
            is_reducing = pre_qty > ZERO and qty < pre_qty and ticker not in bought_tickers
            if is_reducing:
                breach_reducing_used = True
            else:
                tier1_violations.append(
                    RuleViolation(
                        rule_id=rule_id,
                        tier=1,
                        metric_name=rule_id.lower(),
                        current_value=val,
                        limit_value=lim,
                        ticker=ticker,
                        message=msg,
                    )
                )

        if not asset.is_cash_equivalent:
            pre_w = pre.asset_weights.get(ticker, ZERO)
            post_w = post.asset_weights.get(ticker, ZERO)
            if post_w > band.max_single_asset_pct + STRICT_EPS:
                is_reducing = (
                    pre_w > band.max_single_asset_pct + STRICT_EPS
                    and post_w < pre_w
                    and ticker not in bought_tickers
                )
                if is_reducing:
                    breach_reducing_used = True
                else:
                    tier1_violations.append(
                        RuleViolation(
                            rule_id="R06_MAX_SINGLE_ASSET_PCT",
                            tier=1,
                            metric_name=f"weight:{ticker}",
                            current_value=post_w,
                            limit_value=band.max_single_asset_pct,
                            ticker=ticker,
                            message=(
                                f"Post-batch {ticker} weight {post_w:.4f} exceeds cap "
                                f"{band.max_single_asset_pct:.4f}."
                            ),
                        )
                    )

    # 2. Portfolio Equity Cap (R04)
    eq_cap = _effective_equity_cap(client, band)
    if post.equity_pct > eq_cap + STRICT_EPS:
        is_reducing = (
            pre.equity_pct > eq_cap + STRICT_EPS
            and post.equity_pct < pre.equity_pct
            and not _bought_matching_class(batch.orders, assets, "equity")
        )
        if is_reducing:
            breach_reducing_used = True
        else:
            tier1_violations.append(
                RuleViolation(
                    rule_id="R04_MAX_EQUITY_PCT",
                    tier=1,
                    metric_name="equity_pct",
                    current_value=post.equity_pct,
                    limit_value=eq_cap,
                    message=f"Post-batch equity {post.equity_pct:.4f} exceeds cap {eq_cap:.4f}.",
                )
            )

    # 3. Portfolio HY Credit Cap (R08)
    if post.hy_credit_pct > band.max_hy_credit_pct + STRICT_EPS:
        is_reducing = (
            pre.hy_credit_pct > band.max_hy_credit_pct + STRICT_EPS
            and post.hy_credit_pct < pre.hy_credit_pct
            and not _bought_matching_class(batch.orders, assets, "hy_credit")
        )
        if is_reducing:
            breach_reducing_used = True
        else:
            tier1_violations.append(
                RuleViolation(
                    rule_id="R08_MAX_HY_CREDIT_PCT",
                    tier=1,
                    metric_name="hy_credit_pct",
                    current_value=post.hy_credit_pct,
                    limit_value=band.max_hy_credit_pct,
                    message=(
                        f"Post-batch HY credit {post.hy_credit_pct:.4f} exceeds cap "
                        f"{band.max_hy_credit_pct:.4f}."
                    ),
                )
            )

    # 4. Liquid Reserve Floor (R05)
    cash_floor = _effective_cash_floor(client, band)
    if post.liquid_reserve_pct + STRICT_EPS < cash_floor:
        bought_non_t0 = any(
            o.side == "BUY" and not assets.get(o.ticker).is_cash_equivalent for o in batch.orders
        )
        is_improving = (
            pre.liquid_reserve_pct + STRICT_EPS < cash_floor
            and post.liquid_reserve_pct > pre.liquid_reserve_pct
            and not bought_non_t0
        )
        if is_improving:
            breach_reducing_used = True
        else:
            tier1_violations.append(
                RuleViolation(
                    rule_id="R05_MIN_LIQUID_RESERVE_PCT",
                    tier=1,
                    metric_name="liquid_reserve_pct",
                    current_value=post.liquid_reserve_pct,
                    limit_value=cash_floor,
                    message=(
                        f"Post-batch liquid reserve {post.liquid_reserve_pct:.4f} below floor "
                        f"{cash_floor:.4f}."
                    ),
                )
            )

    # 5. Portfolio Duration Cap (R07)
    dur_cap = band.max_portfolio_duration_years
    if post.portfolio_duration > dur_cap + STRICT_EPS:
        bought_high_dur = any(
            o.side == "BUY"
            and assets.get(o.ticker).is_fixed_income
            and assets.get(o.ticker).duration_years > dur_cap
            for o in batch.orders
        )
        is_reducing = (
            pre.portfolio_duration > dur_cap + STRICT_EPS
            and post.portfolio_duration < pre.portfolio_duration
            and not bought_high_dur
        )
        if is_reducing:
            breach_reducing_used = True
        else:
            tier1_violations.append(
                RuleViolation(
                    rule_id="R07_MAX_PORTFOLIO_DURATION",
                    tier=1,
                    metric_name="portfolio_duration",
                    current_value=post.portfolio_duration,
                    limit_value=dur_cap,
                    message=(
                        f"Post-batch duration {post.portfolio_duration:.4f}y exceeds cap "
                        f"{dur_cap:.4f}y."
                    ),
                )
            )

    if tier1_violations:
        return ComplianceVerdict(
            allowed=False,
            rule_ids=tuple(v.rule_id for v in tier1_violations),
            violations=tuple(tier1_violations),
            reason="; ".join(v.message for v in tier1_violations),
            breach_reducing_override=breach_reducing_used,
            turnover_pct=turnover_pct,
            projected_metrics=post,
        )

    # Tier 2 Soft Preference: Daily turnover cap — strictly yields to Tier 1 remediation!
    is_remediation_run = batch.is_remediation or pre_drift.has_remediable_breach
    if not is_remediation_run and turnover_pct > rules.max_daily_turnover_pct + STRICT_EPS:
        v_turn = RuleViolation(
            rule_id="R10_DAILY_TURNOVER_CAP",
            tier=2,
            metric_name="daily_turnover_pct",
            current_value=turnover_pct,
            limit_value=rules.max_daily_turnover_pct,
            message=(
                f"Discretionary turnover {turnover_pct:.4f} exceeds daily cap "
                f"{rules.max_daily_turnover_pct:.4f}."
            ),
        )
        return ComplianceVerdict(
            allowed=False,
            rule_ids=(v_turn.rule_id,),
            violations=(v_turn,),
            reason=v_turn.message,
            turnover_pct=turnover_pct,
            projected_metrics=post,
        )

    reason_text = (
        "Batch allowed (breach-reducing remediation)."
        if breach_reducing_used
        else "All Tier 0/1/2 suitability checks passed."
    )
    return ComplianceVerdict(
        allowed=True,
        reason=reason_text,
        breach_reducing_override=breach_reducing_used,
        turnover_pct=turnover_pct,
        projected_metrics=post,
    )
