"""Constrained target-weight projection optimizer and deterministic fallback builder."""

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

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
    OrderSide,
    ProposedBatch,
    ProposedOrder,
    RemediationConstraints,
)

DEADBAND_PCT = Decimal("0.035")


StrategyMode = Literal["legacy_momentum", "global_inv_vol", "class_inv_vol"]


class OptimizerConfig(BaseModel):
    """Parameterization for cost-reduction bands, thresholds, netting, and Phase 3 overlays."""

    model_config = ConfigDict(frozen=True)

    deadband_pct: Decimal = Field(default=Decimal("0.060"), ge=ZERO, le=Decimal("0.50"))
    rel_band_pct: Decimal = Field(default=ZERO, ge=ZERO, le=Decimal("1.00"))
    cash_sweep_band_pct: Decimal | None = Field(
        default=Decimal("0.020"), ge=ZERO, le=Decimal("0.20")
    )
    min_trade_nav_pct: Decimal = Field(default=Decimal("0.0075"), ge=ZERO, le=Decimal("0.20"))
    spread_band_multiplier: Decimal = Field(default=Decimal("100"), ge=ZERO, le=Decimal("500"))
    rebalance_to_edge_frac: Decimal = Field(default=Decimal("0.25"), ge=ZERO, le=Decimal("0.95"))
    enable_batch_netting: bool = True
    sweep_excess_cash_to_tbill: bool = True
    strategy_mode: StrategyMode = "global_inv_vol"
    target_vol_mult: float | None = Field(default=None, gt=0.0, le=3.0)
    vol_target_min_scale: float = Field(default=0.35, gt=0.0, le=1.0)
    vol_target_max_scale: float = Field(default=1.25, ge=1.0, le=3.0)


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


def _prior_pair_corr(ci: str, cj: str) -> float:
    """Structural domain correlation prior by asset class for anchor volatility scaling."""
    if ci == cj:
        return 0.85 if ci != "tbill_cash" else 0.70
    pair = {ci, cj}
    if pair == {"equity", "hy_credit"}:
        return 0.62
    if pair == {"equity", "ig_credit"}:
        return 0.25
    if pair == {"equity", "sovereign_bond"}:
        return -0.25
    if pair == {"sovereign_bond", "ig_credit"}:
        return 0.72
    if pair == {"sovereign_bond", "hy_credit"}:
        return 0.20
    if pair == {"ig_credit", "hy_credit"}:
        return 0.55
    return 0.05


def _forecast_portfolio_vol(
    weights: Mapping[str, float],
    eligible: list[Asset],
    signals_vol: Mapping[str, float],
    signals_cov: Mapping[str, Mapping[str, float]] | None,
) -> float:
    """Compute ex-ante annualized portfolio volatility sqrt(w^T Sigma w)."""
    active = [a for a in eligible if weights.get(a.ticker, 0.0) > 0.0]
    if not active:
        return 0.0
    var = 0.0
    for a_i in active:
        wi = weights[a_i.ticker]
        vi = max(0.005, signals_vol.get(a_i.ticker, a_i.base_volatility))
        row_i = signals_cov.get(a_i.ticker) if signals_cov is not None else None
        for a_j in active:
            wj = weights[a_j.ticker]
            if row_i is not None and a_j.ticker in row_i:
                cov_ij = row_i[a_j.ticker]
            elif a_i.ticker == a_j.ticker:
                cov_ij = vi * vi
            else:
                cov_ij = 0.0
            var += wi * wj * cov_ij
    return math.sqrt(max(0.0, var))


def _dykstra_project(
    w: dict[str, float],
    non_cash: list[Asset],
    tbills: list[Asset],
    settled_cash_target: float,
    client: ClientProfile,
    band: RiskBandRule,
    buf: Decimal,
) -> tuple[dict[str, float], float, float]:
    """Run 20-pass cyclic Dykstra projection onto client suitability polytope."""
    eq_cap = max(0.0, float(_effective_equity_cap(client, band) - buf))
    hy_cap = max(0.0, float(band.max_hy_credit_pct - buf))
    single_cap = max(0.0, float(band.max_single_asset_pct - buf))
    dur_cap = max(0.0, float(band.max_portfolio_duration_years) - 0.05)
    asset_map = {a.ticker: a for a in non_cash}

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
        for a in non_cash:
            if w.get(a.ticker, 0.0) > single_cap + 1e-9:
                diff = w[a.ticker] - single_cap
                w[a.ticker] = single_cap
                _absorb_excess(diff)
                changed = True

        eq_tickers = [a.ticker for a in non_cash if a.asset_class == "equity"]
        eq_sum = sum(w.get(t, 0.0) for t in eq_tickers)
        if eq_sum > eq_cap + 1e-9 and eq_sum > 0:
            scale = eq_cap / eq_sum
            diff = eq_sum - eq_cap
            for t in eq_tickers:
                w[t] *= scale
            _absorb_excess(diff)
            changed = True

        hy_tickers = [a.ticker for a in non_cash if a.asset_class == "hy_credit"]
        hy_sum = sum(w.get(t, 0.0) for t in hy_tickers)
        if hy_sum > hy_cap + 1e-9 and hy_sum > 0:
            scale = hy_cap / hy_sum
            diff = hy_sum - hy_cap
            for t in hy_tickers:
                w[t] *= scale
            _absorb_excess(diff)
            changed = True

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
    return (w, settled_cash_target, projection_residual)


def _prior_anchor_vol(
    client: ClientProfile,
    band: RiskBandRule,
    eligible: list[Asset],
    buf: Decimal,
) -> float:
    """Compute ex-ante volatility of static suitability baseline for vol-target anchoring."""
    prior_vols = {a.ticker: a.base_volatility for a in eligible}
    zero_mom = {a.ticker: 0.0 for a in eligible}
    w_prior, _, _ = _project_target_weights(
        client=client,
        band=band,
        eligible=eligible,
        signals_mom=zero_mom,
        signals_vol=prior_vols,
        regime_scale=1.0,
        buf=buf,
        config=OptimizerConfig(strategy_mode="legacy_momentum", target_vol_mult=None),
    )
    active = [a for a in eligible if w_prior.get(a.ticker, ZERO) > ZERO]
    var = 0.0
    for a_i in active:
        wi = float(w_prior[a_i.ticker])
        for a_j in active:
            wj = float(w_prior[a_j.ticker])
            rho = (
                1.0
                if a_i.ticker == a_j.ticker
                else _prior_pair_corr(a_i.asset_class, a_j.asset_class)
            )
            var += wi * wj * a_i.base_volatility * a_j.base_volatility * rho
    return math.sqrt(max(0.0, var))


def _allocate_class_inv_vol(
    non_cash: list[Asset],
    signals_vol: Mapping[str, float],
    risky_budget: float,
    client: ClientProfile,
    band: RiskBandRule,
    buf: Decimal,
) -> dict[str, float]:
    """Allocate risky_budget equally across classes (cap-waterfilled) and 1/vol within class."""
    by_class: dict[str, list[Asset]] = {}
    for a in non_cash:
        by_class.setdefault(a.asset_class, []).append(a)
    if not by_class or risky_budget <= 0.0:
        return {}

    eq_cap = max(0.0, float(_effective_equity_cap(client, band) - buf))
    hy_cap = max(0.0, float(band.max_hy_credit_pct - buf))
    single_cap = max(0.0, float(band.max_single_asset_pct - buf))

    class_caps: dict[str, float] = {}
    for ac, ac_assets in by_class.items():
        cap = len(ac_assets) * single_cap
        if ac == "equity":
            cap = min(cap, eq_cap)
        elif ac == "hy_credit":
            cap = min(cap, hy_cap)
        class_caps[ac] = max(0.0, cap)

    # Waterfill equal class budgets against per-class caps
    class_budgets: dict[str, float] = {ac: 0.0 for ac in by_class}
    remaining = risky_budget
    open_classes = [ac for ac in by_class if class_caps[ac] > 1e-9]
    for _ in range(len(by_class) + 1):
        if not open_classes or remaining <= 1e-9:
            break
        share = remaining / len(open_classes)
        next_open: list[str] = []
        spent = 0.0
        for ac in open_classes:
            room = max(0.0, class_caps[ac] - class_budgets[ac])
            add = min(share, room)
            class_budgets[ac] += add
            spent += add
            if class_budgets[ac] + 1e-9 < class_caps[ac]:
                next_open.append(ac)
        remaining -= spent
        open_classes = next_open

    w: dict[str, float] = {}
    for ac, ac_assets in by_class.items():
        budget = class_budgets[ac]
        if budget <= 0.0:
            continue
        inv_vols = {
            a.ticker: 1.0 / max(0.015, signals_vol.get(a.ticker, a.base_volatility))
            for a in ac_assets
        }
        tot = sum(inv_vols.values())
        if tot > 0.0:
            for tk, iv in inv_vols.items():
                w[tk] = budget * iv / tot
    return w


def _project_target_weights(
    client: ClientProfile,
    band: RiskBandRule,
    eligible: list[Asset],
    signals_mom: Mapping[str, float],
    signals_vol: Mapping[str, float],
    regime_scale: float,
    buf: Decimal,
    signals_cov: Mapping[str, Mapping[str, float]] | None = None,
    config: OptimizerConfig | None = None,
) -> tuple[dict[str, Decimal], Decimal, float]:
    """Compute constrained risk-budgeted target weights projected onto suitability polytope.

    Returns (asset_weights, settled_cash_target_weight, max_constraint_residual).
    """
    cfg = config or OptimizerConfig()
    cash_floor = _effective_cash_floor(client, band)
    if cfg.strategy_mode == "legacy_momentum":
        cash_target = min(0.95, float(cash_floor + buf) + (1.0 - regime_scale) * 0.15)
    else:
        cash_target = min(0.95, float(cash_floor + buf))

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

    if not tbills:
        settled_cash_target = cash_target
        tbill_target = 0.0

    risky_budget = max(0.0, 1.0 - settled_cash_target - tbill_target)
    if cfg.strategy_mode == "class_inv_vol":
        w = _allocate_class_inv_vol(non_cash, signals_vol, risky_budget, client, band, buf)
    else:
        raw_scores: dict[str, float] = {}
        for a in non_cash:
            vol = max(0.015, signals_vol.get(a.ticker, a.base_volatility))
            if cfg.strategy_mode == "legacy_momentum":
                mom = signals_mom.get(a.ticker, 0.0)
                score = max(0.10, 1.0 + 0.35 * mom) / vol
                if a.asset_class in {"equity", "hy_credit"}:
                    score *= regime_scale
            else:
                score = 1.0 / vol
            raw_scores[a.ticker] = score

        score_sum = sum(raw_scores.values())
        w = {
            t: (risky_budget * sc / score_sum if score_sum > 0 else 0.0)
            for t, sc in raw_scores.items()
        }

    if tbills and tbill_target > 0:
        per_tb = tbill_target / len(tbills)
        for a in tbills:
            w[a.ticker] = per_tb

    w, settled_cash_target, projection_residual = _dykstra_project(
        w=w,
        non_cash=non_cash,
        tbills=tbills,
        settled_cash_target=settled_cash_target,
        client=client,
        band=band,
        buf=buf,
    )

    # Portfolio-level volatility targeting inside suitability caps (no leverage)
    if cfg.target_vol_mult is not None and non_cash:
        anchor_vol = _prior_anchor_vol(client, band, eligible, buf)
        target_vol = anchor_vol * cfg.target_vol_mult
        forecast_vol = _forecast_portfolio_vol(w, eligible, signals_vol, signals_cov)
        if target_vol > 1e-6 and forecast_vol > 1e-6:
            kappa = min(
                cfg.vol_target_max_scale,
                max(cfg.vol_target_min_scale, target_vol / forecast_vol),
            )
            cur_risky_sum = sum(w.get(a.ticker, 0.0) for a in non_cash)
            if cur_risky_sum > 1e-9:
                max_no_lev_scale = risky_budget / cur_risky_sum
                kappa = min(kappa, max_no_lev_scale)
            if abs(kappa - 1.0) > 1e-4:
                new_risky_sum = 0.0
                for a in non_cash:
                    old_wt = w.get(a.ticker, 0.0)
                    new_wt = old_wt * kappa
                    w[a.ticker] = new_wt
                    new_risky_sum += new_wt
                delta_cash = cur_risky_sum - new_risky_sum
                if tbills:
                    w[tbills[0].ticker] = max(0.0, w.get(tbills[0].ticker, 0.0) + delta_cash)
                else:
                    settled_cash_target = max(0.0, settled_cash_target + delta_cash)

                w, settled_cash_target, projection_residual = _dykstra_project(
                    w=w,
                    non_cash=non_cash,
                    tbills=tbills,
                    settled_cash_target=settled_cash_target,
                    client=client,
                    band=band,
                    buf=buf,
                )

    dec_weights = {t: Decimal(str(round(val, 6))) for t, val in w.items() if val > 1e-6}
    return (dec_weights, Decimal(str(round(settled_cash_target, 6))), projection_residual)


def net_batch_orders(
    orders: list[ProposedOrder],
    market_prices: Mapping[str, Decimal | None],
    assets: AssetUniverse,
    must_liquidate: set[str],
    min_trade_notional: Decimal,
    is_remediation: bool,
) -> list[ProposedOrder]:
    """Net opposing buys and sells within a batch (same-ticker and fungible T-bill pairs)."""
    by_ticker: dict[str, Decimal] = {}
    reasons: dict[str, str] = {}

    for o in orders:
        signed_qty = o.quantity if o.side == "BUY" else -o.quantity
        by_ticker[o.ticker] = by_ticker.get(o.ticker, ZERO) + signed_qty
        if o.reason == "DRIFT_REMEDIATION" or o.ticker not in reasons:
            reasons[o.ticker] = o.reason

    # Net fungible discretionary T0 T-bill buys against T0 T-bill sells (avoid SHV <-> SGOV swap)
    if not is_remediation:
        tbill_sells = [
            tk
            for tk, q in sorted(by_ticker.items())
            if q < ZERO
            and tk not in must_liquidate
            and assets.get(tk).is_cash_equivalent
            and assets.get(tk).settlement_days == 0
        ]
        tbill_buys = [
            tk
            for tk, q in sorted(by_ticker.items())
            if q > ZERO
            and assets.get(tk).is_cash_equivalent
            and assets.get(tk).settlement_days == 0
        ]
        if tbill_sells and tbill_buys:
            sell_idx = 0
            buy_idx = 0
            while sell_idx < len(tbill_sells) and buy_idx < len(tbill_buys):
                s_tk = tbill_sells[sell_idx]
                b_tk = tbill_buys[buy_idx]
                s_px = market_prices.get(s_tk)
                b_px = market_prices.get(b_tk)
                if s_px is None or s_px <= ZERO or b_px is None or b_px <= ZERO:
                    break
                s_val = abs(by_ticker[s_tk]) * s_px
                b_val = by_ticker[b_tk] * b_px
                matched_val = min(s_val, b_val)
                if matched_val > ZERO:
                    by_ticker[s_tk] = quantize_shares(by_ticker[s_tk] + matched_val / s_px)
                    by_ticker[b_tk] = quantize_shares(by_ticker[b_tk] - matched_val / b_px)
                if abs(by_ticker[s_tk]) * s_px < Decimal("1.00"):
                    by_ticker[s_tk] = ZERO
                    sell_idx += 1
                if by_ticker[b_tk] * b_px < Decimal("1.00"):
                    by_ticker[b_tk] = ZERO
                    buy_idx += 1

    netted: list[ProposedOrder] = []
    for tk in sorted(by_ticker):
        q = quantize_shares(by_ticker[tk])
        if q == ZERO:
            continue
        px = market_prices.get(tk)
        if px is None or px <= ZERO:
            continue
        notional = quantize_cents(abs(q) * px)
        _ = min_trade_notional
        if notional < Decimal("1.00"):
            continue
        side: OrderSide = "BUY" if q > ZERO else "SELL"
        netted.append(
            ProposedOrder(
                ticker=tk,
                side=side,
                quantity=abs(q),
                reason=reasons.get(tk, "REBALANCE"),
            )
        )
    netted.sort(key=lambda o: (0 if o.side == "SELL" else 1, o.ticker))
    return netted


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
    config: OptimizerConfig | None = None,
    signals_cov: Mapping[str, Mapping[str, float]] | None = None,
) -> ProposedBatch:
    """Build an atomic ProposedBatch respecting drift remediation, settled cash, and retries."""
    cfg = config or OptimizerConfig()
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
    target_weights, settled_cash_target_w, projection_residual = _project_target_weights(
        client=client,
        band=band,
        eligible=eligible,
        signals_mom=signals_mom,
        signals_vol=signals_vol,
        regime_scale=regime_scale,
        buf=rules.remediation_buffer,
        signals_cov=signals_cov,
        config=cfg,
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

    effective_min_trade = max(rules.min_trade_notional, nav * cfg.min_trade_nav_pct)
    all_tickers = sorted(set(state.holdings.keys()) | set(target_weights.keys()))
    for ticker in all_tickers:
        if ticker in must_liq or not _is_tradable(ticker, market_prices):
            continue
        px = market_prices[ticker]
        assert px is not None and px > ZERO
        asset = assets.get(ticker)
        held_qty = state.holdings.get(ticker, ZERO)
        cur_val = held_qty * px
        tgt_val = target_weights.get(ticker, ZERO) * nav
        delta_dollars = tgt_val - cur_val

        # Skip tiny discretionary trades inside tolerance band unless repairing passive drift.
        # Cash-equivalent T-bills use a tighter sweep band to avoid zero-yield cash drag.
        tgt_w = target_weights.get(ticker, ZERO)
        if asset.is_cash_equivalent and cfg.cash_sweep_band_pct is not None:
            asset_band = cfg.cash_sweep_band_pct
            edge_frac = ZERO
            band_floor = rules.min_trade_notional
        else:
            base_band = max(cfg.deadband_pct, cfg.rel_band_pct * tgt_w)
            asset_band = base_band + (
                (asset.spread_bps / Decimal("10000")) * cfg.spread_band_multiplier
            )
            edge_frac = cfg.rebalance_to_edge_frac
            band_floor = effective_min_trade
        band_dollars = max(band_floor, nav * asset_band)
        if delta_dollars < ZERO:
            if not is_rem and asset.is_cash_equivalent and cfg.sweep_excess_cash_to_tbill:
                # Never sell T0 T-bills into 0% cash; sell T-bills only on-demand to fund buys
                continue
            sell_dollars = abs(delta_dollars)
            if is_rem or sell_dollars >= band_dollars:
                if not is_rem:
                    if edge_frac > ZERO:
                        sell_dollars = max(
                            band_floor,
                            sell_dollars - band_dollars * edge_frac,
                        )
                    sell_dollars *= aggressiveness
                if is_rem or sell_dollars >= band_floor:
                    sell_qty = min(held_qty, quantize_shares(sell_dollars / px))
                    if sell_qty > ZERO and quantize_cents(sell_qty * px) >= Decimal("1.00"):
                        sell_deltas.append((ticker, sell_qty))
        elif delta_dollars > ZERO and not is_rem and delta_dollars >= band_dollars:
            # Never initiate discretionary buys on a remediation-only tick or retry
            buy_dollars = delta_dollars
            if edge_frac > ZERO:
                buy_dollars = max(
                    band_floor,
                    buy_dollars - band_dollars * edge_frac,
                )
            buy_dollars *= aggressiveness
            if buy_dollars >= band_floor:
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
            if scaled_amt < effective_min_trade:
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
    if not is_rem:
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

        used_buy_turn = ZERO
        used_buy_debit = ZERO

        if buy_deltas:
            non_cash_sell_proceeds = sum(
                (
                    quantize_cents(o.quantity * (market_prices[o.ticker] or ZERO))
                    for o in orders
                    if o.side == "SELL" and not assets.get(o.ticker).is_cash_equivalent
                ),
                ZERO,
            )
            # Only non-cash sells increase liquid reserve; T0 T-bill sells convert T0->cash
            cash_floor_dollars = nav * (
                _effective_cash_floor(client, band) + rules.remediation_buffer
            )
            non_t0_buy_headroom = max(
                ZERO,
                (metrics.liquid_reserve_pct * nav)
                - cash_floor_dollars
                + non_cash_sell_proceeds * Decimal("0.99"),
            )
            buy_budget = min(rem_turnover, avail_cash_net)

            eq_headroom = max(
                ZERO,
                (
                    (_effective_equity_cap(client, band) - rules.remediation_buffer)
                    - metrics.equity_pct
                )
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
                if asset.is_cash_equivalent and cfg.sweep_excess_cash_to_tbill:
                    # Excess cash sweep below handles T0 T-bill deployment cleanly without ping-pong
                    continue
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
                if amt >= effective_min_trade:
                    capped_buys.append((ticker, amt))
                    if not asset.is_cash_equivalent:
                        used_non_t0 += amt
                    if asset.asset_class == "equity":
                        used_eq += amt
                    if asset.asset_class == "hy_credit":
                        used_hy += amt

            total_desired_buys = sum((amt for _, amt in capped_buys), ZERO)

            # When T0 cash sweep is enabled, raise settled cash by selling T0 T-bills on-demand
            if cfg.sweep_excess_cash_to_tbill and total_desired_buys > avail_cash_net:
                cash_shortfall = total_desired_buys - avail_cash_net
                max_funding_turn = max(ZERO, (rem_turnover - avail_cash_net) / Decimal("2"))
                target_sell_budget = min(cash_shortfall * Decimal("1.005"), max_funding_turn)
                if target_sell_budget >= effective_min_trade:
                    t0_held = sorted(
                        (
                            assets.get(tk)
                            for tk in state.holdings
                            if state.holdings[tk] > ZERO
                            and assets.get(tk).is_cash_equivalent
                            and assets.get(tk).settlement_days == 0
                            and _is_tradable(tk, market_prices)
                            and tk not in must_liq
                            and tk not in {o.ticker for o in orders}
                        ),
                        key=lambda a: (
                            -(state.holdings[a.ticker] * (market_prices[a.ticker] or ZERO)),
                            a.spread_bps,
                        ),
                    )
                    rem_to_raise = target_sell_budget
                    for tb in t0_held:
                        if rem_to_raise < effective_min_trade:
                            break
                        tb_px = market_prices[tb.ticker]
                        assert tb_px is not None and tb_px > ZERO
                        held_q = state.holdings[tb.ticker]
                        held_val = held_q * tb_px
                        sell_dollars = min(held_val, rem_to_raise)
                        sell_q = min(held_q, quantize_shares(sell_dollars / tb_px))
                        if sell_q > ZERO:
                            s_notional = quantize_cents(sell_q * tb_px)
                            if s_notional >= effective_min_trade:
                                s_tx = compute_order_tx_cost(s_notional, tb, rules)
                                orders.append(
                                    ProposedOrder(
                                        ticker=tb.ticker,
                                        side="SELL",
                                        quantity=sell_q,
                                        reason="REBALANCE",
                                    )
                                )
                                t0_proceeds += s_notional - s_tx
                                rem_to_raise -= s_notional
                                rem_turnover = max(ZERO, rem_turnover - s_notional)
                                avail_cash = max(ZERO, base_cash + t0_proceeds - Decimal("5.00"))
                                avail_cash_net = avail_cash * Decimal("0.996")

            buy_budget = min(rem_turnover, avail_cash_net)
            if total_desired_buys > ZERO and buy_budget > effective_min_trade:
                scale = min(Decimal("1"), buy_budget / total_desired_buys)
                for ticker, amt in capped_buys:
                    scaled_amt = amt * scale
                    if scaled_amt < effective_min_trade:
                        continue
                    px = market_prices[ticker]
                    assert px is not None
                    buy_qty = quantize_shares(scaled_amt / px)
                    if buy_qty > ZERO:
                        notional = quantize_cents(buy_qty * px)
                        tx = compute_order_tx_cost(notional, assets.get(ticker), rules)
                        used_buy_turn += notional
                        used_buy_debit += notional + tx
                        orders.append(
                            ProposedOrder(
                                ticker=ticker,
                                side="BUY",
                                quantity=buy_qty,
                                reason="REBALANCE",
                            )
                        )

        # Sweep excess idle settled cash into lowest-spread T0 T-bill to avoid zero-yield cash drag
        if cfg.sweep_excess_cash_to_tbill:
            cash_after_buys = base_cash + t0_proceeds - used_buy_debit
            cash_buf = nav * settled_cash_target_w + Decimal("5.00")
            excess_cash = cash_after_buys - cash_buf
            sweep_band = (
                cfg.cash_sweep_band_pct if cfg.cash_sweep_band_pct is not None else cfg.deadband_pct
            )
            sweep_trigger = max(rules.min_trade_notional, nav * sweep_band)
            rem_turn_after = max(ZERO, rem_turnover - used_buy_turn)
            already_traded = {o.ticker for o in orders}
            t0_tbills = sorted(
                (
                    a
                    for a in eligible
                    if a.is_cash_equivalent
                    and a.settlement_days == 0
                    and a.ticker not in already_traded
                ),
                key=lambda a: (a.spread_bps, a.ticker),
            )
            if excess_cash >= sweep_trigger and rem_turn_after >= sweep_trigger and t0_tbills:
                sweep_asset = t0_tbills[0]
                sweep_px = market_prices[sweep_asset.ticker]
                assert sweep_px is not None and sweep_px > ZERO
                sweep_dollars = min(excess_cash * Decimal("0.996"), rem_turn_after)
                if sweep_dollars >= sweep_trigger:
                    sweep_qty = quantize_shares(sweep_dollars / sweep_px)
                    if sweep_qty > ZERO:
                        orders.append(
                            ProposedOrder(
                                ticker=sweep_asset.ticker,
                                side="BUY",
                                quantity=sweep_qty,
                                reason="REBALANCE",
                            )
                        )

    if cfg.enable_batch_netting and orders:
        orders = net_batch_orders(
            orders=orders,
            market_prices=market_prices,
            assets=assets,
            must_liquidate=must_liq,
            min_trade_notional=effective_min_trade,
            is_remediation=is_rem,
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
