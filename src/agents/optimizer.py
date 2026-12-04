"""Constrained target-weight projection optimizer and deterministic fallback builder."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from assets.models import Asset, AssetUniverse
from clients.models import (
    ZERO,
    AccountState,
    ClientProfile,
    quantize_cents,
    quantize_shares,
)
from compliance.engine import (
    _effective_cash_floor,
    _effective_duration_cap,
    _effective_equity_cap,
    _effective_settlement_cap,
    _is_tradable,
    compute_order_tx_cost,
)
from compliance.models import RiskBandRule, RuleSet
from compliance.schemas import (
    DriftReport,
    ProposedBatch,
    ProposedOrder,
    RemediationConstraints,
)

DEADBAND_PCT = Decimal("0.035")


def _eligible_assets(
    client: ClientProfile,
    band: RiskBandRule,
    assets: AssetUniverse,
    market_prices: Mapping[str, Decimal | None],
    remediation: RemediationConstraints,
) -> list[Asset]:
    forbidden = set(remediation.forbidden_buy_tickers)
    max_dur = _effective_duration_cap(client, band)
    max_settle = _effective_settlement_cap(client, band)
    eligible: list[Asset] = []

    for ticker in assets.tickers():
        if not _is_tradable(ticker, market_prices):
            continue
        if ticker in forbidden:
            continue
        asset = assets.get(ticker)
        if asset.asset_class in client.excluded_asset_classes:
            continue
        if asset.settlement_days > max_settle:
            continue
        if asset.is_fixed_income:
            if asset.credit_rank > band.max_credit_rank:
                continue
            if asset.duration_years > max_dur:
                continue
        if asset.asset_class == "equity" and _effective_equity_cap(client, band) <= ZERO:
            continue
        if asset.asset_class == "hy_credit" and band.max_hy_credit_pct <= ZERO:
            continue
        eligible.append(asset)
    return eligible


def _project_target_weights(
    client: ClientProfile,
    band: RiskBandRule,
    eligible: list[Asset],
    signals_mom: Mapping[str, float],
    signals_vol: Mapping[str, float],
    regime_scale: float,
    buf: Decimal,
) -> tuple[dict[str, Decimal], Decimal, float]:
    """Compute constrained risk-budgeted target weights projected onto suitability polytope.

    Returns (asset_weights, settled_cash_target_weight, max_constraint_residual).
    """
    cash_floor = _effective_cash_floor(client, band)
    cash_target = min(0.95, float(cash_floor + buf) + (1.0 - regime_scale) * 0.15)
    # Keep 1.5% operational cash buffer for fees/buys; route remaining reserve into T0 T-bills
    settled_cash_target = max(0.015, min(0.04, cash_target * 0.15))
    tbill_target = max(0.0, cash_target - settled_cash_target)

    tbills = [a for a in eligible if a.is_cash_equivalent]
    non_cash = [a for a in eligible if not a.is_cash_equivalent]

    if not tbills or not non_cash:
        if not non_cash and tbills:
            weights: dict[str, float] = {}
            per_tb = (1.0 - settled_cash_target) / len(tbills)
            for a in tbills:
                weights[a.ticker] = per_tb
            return (
                {k: Decimal(str(round(v, 6))) for k, v in weights.items()},
                Decimal(str(round(settled_cash_target, 6))),
                0.0,
            )
        if not non_cash:
            return ({}, Decimal("1"), 0.0)

    # If no T-bills are eligible/tradable, hold entire cash floor in settled cash
    if not tbills:
        settled_cash_target = cash_target
        tbill_target = 0.0

    # Raw inverse-volatility momentum-tilted weights on non-cash universe
    raw_scores: dict[str, float] = {}
    for a in non_cash:
        mom = signals_mom.get(a.ticker, 0.0)
        vol = max(0.015, signals_vol.get(a.ticker, a.base_volatility))
        score = max(0.10, 1.0 + 0.35 * mom) / vol
        if a.asset_class in {"equity", "hy_credit"}:
            score *= regime_scale
        raw_scores[a.ticker] = score

    risky_budget = max(0.0, 1.0 - settled_cash_target - tbill_target)
    score_sum = sum(raw_scores.values())
    w: dict[str, float] = {
        t: (risky_budget * sc / score_sum if score_sum > 0 else 0.0) for t, sc in raw_scores.items()
    }
    if tbills and tbill_target > 0:
        per_tb = tbill_target / len(tbills)
        for a in tbills:
            w[a.ticker] = per_tb

    # Iterative Dykstra-style cyclic projection onto client suitability polytope
    eq_cap = max(0.0, float(_effective_equity_cap(client, band) - buf))
    hy_cap = max(0.0, float(band.max_hy_credit_pct - buf))
    single_cap = max(0.0, float(band.max_single_asset_pct - buf))
    dur_cap = max(0.0, float(band.max_portfolio_duration_years) - 0.05)

    asset_map = {a.ticker: a for a in eligible}

    def _absorb_excess(excess: float) -> None:
        nonlocal settled_cash_target
        if excess <= 0:
            return
        if tbills:
            w[tbills[0].ticker] = w.get(tbills[0].ticker, 0.0) + excess
        else:
            settled_cash_target += excess

    for _ in range(20):
        changed = False
        # 1. Single-asset cap (non-cash only)
        for a in non_cash:
            if w.get(a.ticker, 0.0) > single_cap + 1e-9:
                diff = w[a.ticker] - single_cap
                w[a.ticker] = single_cap
                _absorb_excess(diff)
                changed = True

        # 2. Equity cap
        eq_tickers = [a.ticker for a in non_cash if a.asset_class == "equity"]
        eq_sum = sum(w.get(t, 0.0) for t in eq_tickers)
        if eq_sum > eq_cap + 1e-9 and eq_sum > 0:
            scale = eq_cap / eq_sum
            diff = eq_sum - eq_cap
            for t in eq_tickers:
                w[t] *= scale
            _absorb_excess(diff)
            changed = True

        # 3. HY credit cap
        hy_tickers = [a.ticker for a in non_cash if a.asset_class == "hy_credit"]
        hy_sum = sum(w.get(t, 0.0) for t in hy_tickers)
        if hy_sum > hy_cap + 1e-9 and hy_sum > 0:
            scale = hy_cap / hy_sum
            diff = hy_sum - hy_cap
            for t in hy_tickers:
                w[t] *= scale
            _absorb_excess(diff)
            changed = True

        # 4. Portfolio weighted duration cap
        fi_tickers = [a.ticker for a in non_cash if a.is_fixed_income]
        port_dur = sum(w.get(t, 0.0) * float(asset_map[t].duration_years) for t in fi_tickers)
        if port_dur > dur_cap + 1e-9 and port_dur > 0:
            scale = dur_cap / port_dur
            diff = 0.0
            for t in fi_tickers:
                new_wt = w[t] * scale
                diff += w[t] - new_wt
                w[t] = new_wt
            _absorb_excess(diff)
            changed = True

        if not changed:
            break

    single_residual = max(
        (max(0.0, w.get(a.ticker, 0.0) - single_cap) for a in non_cash),
        default=0.0,
    )
    eq_residual = max(
        0.0,
        sum(w.get(a.ticker, 0.0) for a in non_cash if a.asset_class == "equity") - eq_cap,
    )
    hy_residual = max(
        0.0,
        sum(w.get(a.ticker, 0.0) for a in non_cash if a.asset_class == "hy_credit") - hy_cap,
    )
    dur_residual = max(
        0.0,
        sum(
            w.get(a.ticker, 0.0) * float(asset_map[a.ticker].duration_years)
            for a in non_cash
            if a.is_fixed_income
        )
        - dur_cap,
    )
    projection_residual = max(single_residual, eq_residual, hy_residual, dur_residual)

    dec_weights = {t: Decimal(str(round(val, 6))) for t, val in w.items() if val > 1e-6}
    return (dec_weights, Decimal(str(round(settled_cash_target, 6))), projection_residual)


def propose_portfolio_batch(
    client: ClientProfile,
    state: AccountState,
    drift_report: DriftReport,
    market_prices: Mapping[str, Decimal | None],
    signals_mom: Mapping[str, float],
    signals_vol: Mapping[str, float],
    regime_scale: float,
    assets: AssetUniverse,
    rules: RuleSet,
    attempt: int = 1,
) -> ProposedBatch:
    """Build an atomic ProposedBatch respecting drift remediation, settled cash, and retries."""
    band = rules.get_band(client.risk_band)
    metrics = drift_report.metrics
    nav = metrics.nav
    if nav <= ZERO:
        return ProposedBatch(client_id=client.client_id, tick=state.tick, orders=())

    remediation = drift_report.remediation
    is_rem = remediation.has_passive_breach and drift_report.has_remediable_breach

    # On final retry (attempt >= 3), fall back to minimal remediation or HOLD
    if attempt >= 3:
        return build_minimal_remediation_batch(
            client, state, drift_report, market_prices, assets, rules
        )

    eligible = _eligible_assets(client, band, assets, market_prices, remediation)
    target_weights, _, projection_residual = _project_target_weights(
        client=client,
        band=band,
        eligible=eligible,
        signals_mom=signals_mom,
        signals_vol=signals_vol,
        regime_scale=regime_scale,
        buf=rules.remediation_buffer,
    )

    # On retry attempt == 2, damp discretionary rebalancing aggressiveness by 50%
    aggressiveness = Decimal("1.0") if attempt <= 1 else Decimal("0.5")

    orders: list[ProposedOrder] = []
    must_liq = set(remediation.must_liquidate_tickers)

    # 1. Mandatory liquidations of ineligible held positions
    for ticker in sorted(must_liq):
        held_qty = state.holdings.get(ticker, ZERO)
        if held_qty > ZERO and _is_tradable(ticker, market_prices):
            orders.append(
                ProposedOrder(
                    ticker=ticker,
                    side="SELL",
                    quantity=held_qty,
                    reason="DRIFT_REMEDIATION",
                )
            )

    # 2. Target rebalancing & category drift reduction
    sell_deltas: list[tuple[str, Decimal]] = []
    buy_deltas: list[tuple[str, Decimal]] = []

    all_tickers = sorted(set(state.holdings.keys()) | set(target_weights.keys()))
    for ticker in all_tickers:
        if ticker in must_liq or not _is_tradable(ticker, market_prices):
            continue
        px = market_prices[ticker]
        assert px is not None and px > ZERO
        held_qty = state.holdings.get(ticker, ZERO)
        cur_val = held_qty * px
        tgt_val = target_weights.get(ticker, ZERO) * nav
        delta_dollars = tgt_val - cur_val

        # Skip tiny discretionary trades inside deadband unless repairing passive drift
        min_notional = max(rules.min_trade_notional, nav * DEADBAND_PCT)
        if delta_dollars < ZERO:
            sell_dollars = abs(delta_dollars)
            if is_rem or sell_dollars >= min_notional:
                if not is_rem:
                    sell_dollars *= aggressiveness
                sell_qty = min(held_qty, quantize_shares(sell_dollars / px))
                if sell_qty > ZERO and quantize_cents(sell_qty * px) >= Decimal("1.00"):
                    sell_deltas.append((ticker, sell_qty))
        elif delta_dollars > ZERO and not is_rem:
            # Never initiate discretionary buys on a remediation-only tick or retry
            buy_dollars = delta_dollars * aggressiveness
            if buy_dollars >= min_notional:
                buy_deltas.append((ticker, buy_dollars))

    # Build SELL orders first (scaling discretionary sells+buys jointly inside daily turnover cap)
    t0_proceeds = ZERO
    mandatory_turnover = ZERO
    for o in orders:
        px = market_prices[o.ticker]
        assert px is not None
        notional = quantize_cents(o.quantity * px)
        mandatory_turnover += notional
        asset = assets.get(o.ticker)
        tx = compute_order_tx_cost(notional, asset, rules)
        if asset.settlement_days == 0:
            t0_proceeds += notional - tx

    # Compute desired buy/sell dollar notionals for discretionary trades
    sell_dollars_list: list[tuple[str, Decimal]] = []
    for ticker, qty in sell_deltas:
        px = market_prices[ticker]
        assert px is not None
        sell_dollars_list.append((ticker, quantize_cents(qty * px)))

    if not is_rem:
        max_turn_dollars = nav * rules.max_daily_turnover_pct * Decimal("0.90")
        avail_turn = max(ZERO, max_turn_dollars - mandatory_turnover)
        desired_sell_total = sum((amt for _, amt in sell_dollars_list), ZERO)
        desired_buy_total = sum((amt for _, amt in buy_deltas), ZERO)

        # Estimate cash available after scaled sells so buy/sell scaling is joint
        base_cash = (
            state.settled_cash
            if rules.settled_cash_policy == "settled_cash"
            else state.effective_cash
        )
        # Allocate turnover budget proportionally between discretionary sells and buys
        desired_total = desired_sell_total + desired_buy_total
        turn_scale = (
            min(Decimal("1"), avail_turn / desired_total) if desired_total > ZERO else Decimal("1")
        )
        scaled_sell_deltas: list[tuple[str, Decimal]] = []
        for ticker, amt in sell_dollars_list:
            px = market_prices[ticker]
            assert px is not None
            scaled_amt = amt * turn_scale
            if scaled_amt < rules.min_trade_notional:
                continue
            qty = min(state.holdings.get(ticker, ZERO), quantize_shares(scaled_amt / px))
            if qty > ZERO:
                notional = quantize_cents(qty * px)
                asset = assets.get(ticker)
                tx = compute_order_tx_cost(notional, asset, rules)
                if asset.settlement_days == 0:
                    t0_proceeds += notional - tx
                scaled_sell_deltas.append((ticker, qty))
        sell_deltas = scaled_sell_deltas
    else:
        for ticker, qty in sell_deltas:
            px = market_prices[ticker]
            assert px is not None
            notional = quantize_cents(qty * px)
            asset = assets.get(ticker)
            tx = compute_order_tx_cost(notional, asset, rules)
            if asset.settlement_days == 0:
                t0_proceeds += notional - tx

    for ticker, qty in sell_deltas:
        orders.append(
            ProposedOrder(
                ticker=ticker,
                side="SELL",
                quantity=qty,
                reason="DRIFT_REMEDIATION" if is_rem else "REBALANCE",
            )
        )

    # Enforce settled cash budget and category caps on discretionary BUYs
    if not is_rem and buy_deltas:
        max_turn_dollars = nav * rules.max_daily_turnover_pct * Decimal("0.90")
        used_sell_turn = sum(
            (quantize_cents(o.quantity * (market_prices[o.ticker] or ZERO)) for o in orders),
            ZERO,
        )
        rem_turnover = max(ZERO, max_turn_dollars - used_sell_turn)

        base_cash = (
            state.settled_cash
            if rules.settled_cash_policy == "settled_cash"
            else state.effective_cash
        )
        avail_cash = max(ZERO, base_cash + t0_proceeds - Decimal("5.00"))
        avail_cash_net = avail_cash * Decimal("0.996")

        non_cash_sell_proceeds = sum(
            (
                quantize_cents(o.quantity * (market_prices[o.ticker] or ZERO))
                for o in orders
                if o.side == "SELL" and not assets.get(o.ticker).is_cash_equivalent
            ),
            ZERO,
        )
        # Only non-cash sells increase liquid reserve; T0 T-bill sells merely convert T0->cash
        cash_floor_dollars = nav * (_effective_cash_floor(client, band) + rules.remediation_buffer)
        non_t0_buy_headroom = max(
            ZERO,
            (metrics.liquid_reserve_pct * nav)
            - cash_floor_dollars
            + non_cash_sell_proceeds * Decimal("0.99"),
        )
        buy_budget = min(rem_turnover, avail_cash_net)

        # Split discretionary buys into T0 cash equivalents vs risky/bond buys
        non_t0_desired = sum(
            (amt for t, amt in buy_deltas if not assets.get(t).is_cash_equivalent), ZERO
        )
        eq_headroom = max(
            ZERO,
            ((_effective_equity_cap(client, band) - rules.remediation_buffer) - metrics.equity_pct)
            * nav
            + sum(
                (
                    quantize_cents(o.quantity * (market_prices[o.ticker] or ZERO))
                    for o in orders
                    if assets.get(o.ticker).asset_class == "equity"
                ),
                ZERO,
            ),
        )
        hy_headroom = max(
            ZERO,
            ((band.max_hy_credit_pct - rules.remediation_buffer) - metrics.hy_credit_pct) * nav
            + sum(
                (
                    quantize_cents(o.quantity * (market_prices[o.ticker] or ZERO))
                    for o in orders
                    if assets.get(o.ticker).asset_class == "hy_credit"
                ),
                ZERO,
            ),
        )

        # Filter/cap individual buys against category & cash-floor headroom before joint scaling
        capped_buys: list[tuple[str, Decimal]] = []
        used_non_t0 = ZERO
        used_eq = ZERO
        used_hy = ZERO
        for ticker, amt in buy_deltas:
            asset = assets.get(ticker)
            px = market_prices[ticker]
            assert px is not None
            cur_val = state.holdings.get(ticker, ZERO) * px
            if not asset.is_cash_equivalent:
                single_room = max(
                    ZERO,
                    (band.max_single_asset_pct - rules.remediation_buffer) * nav - cur_val,
                )
                amt = min(amt, single_room, max(ZERO, non_t0_buy_headroom - used_non_t0))
            if asset.asset_class == "equity":
                amt = min(amt, max(ZERO, eq_headroom - used_eq))
            if asset.asset_class == "hy_credit":
                amt = min(amt, max(ZERO, hy_headroom - used_hy))
            if amt >= rules.min_trade_notional:
                capped_buys.append((ticker, amt))
                if not asset.is_cash_equivalent:
                    used_non_t0 += amt
                if asset.asset_class == "equity":
                    used_eq += amt
                if asset.asset_class == "hy_credit":
                    used_hy += amt
        _ = non_t0_desired

        total_desired_buys = sum((amt for _, amt in capped_buys), ZERO)
        if total_desired_buys > ZERO and buy_budget > rules.min_trade_notional:
            scale = min(Decimal("1"), buy_budget / total_desired_buys)
            for ticker, amt in capped_buys:
                scaled_amt = amt * scale
                if scaled_amt < rules.min_trade_notional:
                    continue
                px = market_prices[ticker]
                assert px is not None
                buy_qty = quantize_shares(scaled_amt / px)
                if buy_qty > ZERO:
                    orders.append(
                        ProposedOrder(
                            ticker=ticker,
                            side="BUY",
                            quantity=buy_qty,
                            reason="REBALANCE",
                        )
                    )

    return ProposedBatch(
        client_id=client.client_id,
        tick=state.tick,
        orders=tuple(orders),
        is_remediation=is_rem,
        proposing_agent="PortfolioConstructionAgent",
        projection_residual=projection_residual,
    )


def build_minimal_remediation_batch(
    client: ClientProfile,
    state: AccountState,
    drift_report: DriftReport,
    market_prices: Mapping[str, Decimal | None],
    assets: AssetUniverse,
    rules: RuleSet,
) -> ProposedBatch:
    """Deterministic fallback: minimal pure-sell trades fixing passive breaches, or HOLD."""
    if not drift_report.has_remediable_breach:
        return ProposedBatch(
            client_id=client.client_id,
            tick=state.tick,
            orders=(),
            is_remediation=False,
            proposing_agent="FallbackRemediationNode",
        )

    band = rules.get_band(client.risk_band)
    nav = drift_report.metrics.nav
    remediation = drift_report.remediation
    sell_map: dict[str, Decimal] = {}

    def _add_sell(ticker: str, qty: Decimal) -> None:
        if qty <= ZERO or not _is_tradable(ticker, market_prices):
            return
        held = state.holdings.get(ticker, ZERO)
        cur = sell_map.get(ticker, ZERO)
        sell_map[ticker] = min(held, quantize_shares(cur + qty))

    # 1. Ineligible holdings -> 100% liquidation
    for ticker in remediation.must_liquidate_tickers:
        _add_sell(ticker, state.holdings.get(ticker, ZERO))

    # 2. Single-asset concentration breach
    for v in drift_report.violations:
        if v.rule_id == "R06_MAX_SINGLE_ASSET_PCT" and v.ticker is not None:
            px = market_prices.get(v.ticker)
            if px is not None and px > ZERO:
                target_w = max(ZERO, band.max_single_asset_pct - rules.remediation_buffer)
                excess_dollars = max(ZERO, (v.current_value - target_w) * nav)
                _add_sell(v.ticker, quantize_shares(excess_dollars / px))

    # 3. Equity breach
    if remediation.max_equity_pct_cap is not None:
        eq_excess = max(
            ZERO, (drift_report.metrics.equity_pct - remediation.max_equity_pct_cap) * nav
        )
        eq_held = [
            (t, state.holdings[t])
            for t in sorted(state.holdings)
            if state.holdings[t] > ZERO
            and assets.get(t).asset_class == "equity"
            and _is_tradable(t, market_prices)
        ]
        eq_total_val = sum(qty * (market_prices[t] or ZERO) for t, qty in eq_held)
        if eq_total_val > ZERO:
            frac = min(Decimal("1"), eq_excess / eq_total_val)
            for t, qty in eq_held:
                _add_sell(t, quantize_shares(qty * frac))

    # 4. HY credit breach
    if remediation.max_hy_credit_pct_cap is not None:
        hy_excess = max(
            ZERO, (drift_report.metrics.hy_credit_pct - remediation.max_hy_credit_pct_cap) * nav
        )
        hy_held = [
            (t, state.holdings[t])
            for t in sorted(state.holdings)
            if state.holdings[t] > ZERO
            and assets.get(t).asset_class == "hy_credit"
            and _is_tradable(t, market_prices)
        ]
        hy_total_val = sum(qty * (market_prices[t] or ZERO) for t, qty in hy_held)
        if hy_total_val > ZERO:
            frac = min(Decimal("1"), hy_excess / hy_total_val)
            for t, qty in hy_held:
                _add_sell(t, quantize_shares(qty * frac))

    # 5. Portfolio duration breach -> trim highest-duration tradable bonds proportionally
    if remediation.max_portfolio_duration_cap is not None:
        dur_excess = max(
            ZERO,
            drift_report.metrics.portfolio_duration - remediation.max_portfolio_duration_cap,
        )
        fi_held = sorted(
            [
                (t, state.holdings[t], assets.get(t).duration_years)
                for t in state.holdings
                if state.holdings[t] > ZERO
                and assets.get(t).is_fixed_income
                and _is_tradable(t, market_prices)
            ],
            key=lambda x: x[2],
            reverse=True,
        )
        remaining_dur_dollars = dur_excess * nav
        for t, qty, dur in fi_held:
            if remaining_dur_dollars <= ZERO or dur <= ZERO:
                break
            px = market_prices[t]
            assert px is not None
            pos_val = qty * px
            max_dur_contrib = pos_val * dur
            if max_dur_contrib >= remaining_dur_dollars:
                sell_dollars = remaining_dur_dollars / dur
                _add_sell(t, quantize_shares(sell_dollars / px))
                remaining_dur_dollars = ZERO
            else:
                _add_sell(t, qty)
                remaining_dur_dollars -= max_dur_contrib

    # 6. Cash reserve floor breach -> sell proportional non-cash assets
    if remediation.min_liquid_reserve_pct_floor is not None:
        cash_shortfall = max(
            ZERO,
            (remediation.min_liquid_reserve_pct_floor - drift_report.metrics.liquid_reserve_pct)
            * nav,
        )
        non_cash_held = [
            (t, state.holdings[t])
            for t in sorted(state.holdings)
            if state.holdings[t] > ZERO
            and not assets.get(t).is_cash_equivalent
            and _is_tradable(t, market_prices)
        ]
        # Exclude already fully queued sells
        avail_val = ZERO
        for t, qty in non_cash_held:
            rem_qty = qty - sell_map.get(t, ZERO)
            px = market_prices[t]
            if rem_qty > ZERO and px is not None:
                avail_val += rem_qty * px
        if avail_val > ZERO and cash_shortfall > ZERO:
            frac = min(Decimal("1"), (cash_shortfall * Decimal("1.02")) / avail_val)
            for t, qty in non_cash_held:
                rem_qty = qty - sell_map.get(t, ZERO)
                if rem_qty > ZERO:
                    _add_sell(t, quantize_shares(rem_qty * frac))

    orders = tuple(
        ProposedOrder(ticker=t, side="SELL", quantity=q, reason="DRIFT_REMEDIATION")
        for t, q in sorted(sell_map.items())
        if q > ZERO
    )
    return ProposedBatch(
        client_id=client.client_id,
        tick=state.tick,
        orders=orders,
        is_remediation=True,
        proposing_agent="FallbackRemediationNode",
    )
