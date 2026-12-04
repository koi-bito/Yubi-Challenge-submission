"""Correlated fat-tailed (Student-t GARCH) synthetic market & client generators."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Literal

import numpy as np
import pandas as pd

from assets.models import Asset, AssetClass, AssetUniverse
from clients.models import ClientProfile, quantize_cents, quantize_shares
from compliance.models import RuleSet

ScenarioRegime = Literal["normal", "crash", "rate_shock"]

ASSET_CLASS_EXPECTED_RETURN: dict[str, float] = {
    "tbill_cash": 0.044,
    "sovereign_bond": 0.048,
    "ig_credit": 0.056,
    "hy_credit": 0.072,
    "equity": 0.095,
}


def _trading_dates(start: date, count: int) -> list[str]:
    dates: list[str] = []
    cur = start
    while len(dates) < count:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)
    return dates


def _build_correlation_matrix(asset_list: list[Asset]) -> np.ndarray:
    n = len(asset_list)
    corr = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            ci = asset_list[i].asset_class
            cj = asset_list[j].asset_class
            if ci == cj:
                rho = 0.85 if ci != "tbill_cash" else 0.70
            elif {ci, cj} == {"equity", "hy_credit"}:
                rho = 0.62
            elif {ci, cj} == {"equity", "ig_credit"}:
                rho = 0.25
            elif {ci, cj} == {"equity", "sovereign_bond"}:
                rho = -0.25
            elif {ci, cj} == {"sovereign_bond", "ig_credit"}:
                rho = 0.72
            elif {ci, cj} == {"sovereign_bond", "hy_credit"}:
                rho = 0.20
            elif {ci, cj} == {"ig_credit", "hy_credit"}:
                rho = 0.55
            else:
                rho = 0.05
            corr[i, j] = rho
            corr[j, i] = rho
    # Ensure positive-definiteness via small ridge if needed
    eigvals = np.linalg.eigvalsh(corr)
    if np.min(eigvals) <= 1e-6:
        corr = corr + (1e-4 - float(np.min(eigvals))) * np.eye(n)
    return corr


def generate_synthetic_market(
    assets: AssetUniverse,
    n_days: int = 564,
    seed: int = 42,
    regime: ScenarioRegime = "normal",
    start_date: date = date(2024, 1, 2),
) -> pd.DataFrame:
    """Generate fat-tailed Student-t GARCH(1,1) multi-asset daily prices."""
    rng = np.random.default_rng(seed)
    tickers = list(assets.tickers())
    asset_list = [assets.get(t) for t in tickers]
    n_assets = len(asset_list)

    corr = _build_correlation_matrix(asset_list)
    chol = np.linalg.cholesky(corr)

    # Daily parameters
    dt = 1.0 / 252.0
    annual_mu = np.array(
        [ASSET_CLASS_EXPECTED_RETURN[a.asset_class] for a in asset_list], dtype=np.float64
    )
    annual_vol = np.array([a.base_volatility for a in asset_list], dtype=np.float64)
    uncond_var = (annual_vol**2) * dt

    # GARCH(1,1) params: omega + alpha * eps^2 + beta * h_{t-1}
    alpha = 0.08
    beta = 0.88
    omega = uncond_var * (1.0 - alpha - beta)
    df_t = 5.0  # Student-t degrees of freedom for fat tails
    t_scale = np.sqrt((df_t - 2.0) / df_t)

    # Initial state
    h = uncond_var.copy()
    prices = np.zeros((n_days, n_assets), dtype=np.float64)
    prices[0] = np.full(n_assets, 100.0, dtype=np.float64)

    for t in range(1, n_days):
        z_norm = rng.standard_normal(n_assets)
        chi = rng.chisquare(df_t)
        t_shocks = (chol @ z_norm) * np.sqrt(df_t / chi) * t_scale

        # Regime shocks after warmup (warmup ~60 days)
        drift_adj = np.zeros(n_assets, dtype=np.float64)
        vol_mult = np.ones(n_assets, dtype=np.float64)
        if regime == "crash" and 180 <= t <= 230:
            for idx, a in enumerate(asset_list):
                if a.asset_class == "equity":
                    drift_adj[idx] = -0.0075
                    vol_mult[idx] = 2.4
                elif a.asset_class == "hy_credit":
                    drift_adj[idx] = -0.0040
                    vol_mult[idx] = 1.9
                elif a.asset_class == "ig_credit":
                    drift_adj[idx] = -0.0012
                    vol_mult[idx] = 1.4
                elif a.asset_class == "sovereign_bond":
                    drift_adj[idx] = 0.0010
        elif regime == "rate_shock" and 200 <= t <= 255:
            for idx, a in enumerate(asset_list):
                if a.asset_class in {"sovereign_bond", "ig_credit"}:
                    dur_factor = float(a.duration_years) / 10.0
                    drift_adj[idx] = -0.0035 * max(0.3, dur_factor)
                    vol_mult[idx] = 2.0
                elif a.asset_class == "hy_credit":
                    drift_adj[idx] = -0.0025
                    vol_mult[idx] = 1.7
                elif a.asset_class == "equity":
                    drift_adj[idx] = -0.0018
                    vol_mult[idx] = 1.5

        sig = np.sqrt(h) * vol_mult
        eps = sig * t_shocks
        daily_ret = (annual_mu - 0.5 * (sig**2) * 252.0) * dt + drift_adj + eps
        # T-bill cash experiences minimal noise
        for idx, a in enumerate(asset_list):
            if a.is_cash_equivalent:
                daily_ret[idx] = annual_mu[idx] * dt + 0.0001 * t_shocks[idx]

        prices[t] = prices[t - 1] * np.exp(daily_ret)
        h = omega + alpha * (eps**2) + beta * h

    dates = _trading_dates(start_date, n_days)
    df = pd.DataFrame(np.round(prices, 4), columns=tickers)
    df.insert(0, "date", dates)
    return df


def generate_sample_clients(
    assets: AssetUniverse,
    rules: RuleSet,
    initial_prices: dict[str, Decimal],
    seed: int = 42,
    count: int = 50,
) -> list[ClientProfile]:
    """Generate `count` genuinely distinct synthetic client profiles across all risk bands."""
    rng = np.random.default_rng(seed)
    bands = sorted(rules.risk_bands.keys())
    band_profiles: dict[str, tuple[float, float, float, float, int]] = {
        # (min_horizon, max_horizon, min_liq, max_liq, max_settle)
        "ultra_conservative": (0.5, 3.0, 0.20, 0.35, 1),
        "conservative": (2.0, 6.0, 0.12, 0.25, 2),
        "moderate": (5.0, 12.0, 0.08, 0.16, 2),
        "growth": (8.0, 18.0, 0.05, 0.12, 3),
        "aggressive": (12.0, 25.0, 0.05, 0.10, 3),
    }

    clients: list[ClientProfile] = []
    for idx in range(count):
        band_name = bands[idx % len(bands)]
        rule = rules.get_band(band_name)
        h_min, h_max, l_min, l_max, max_s = band_profiles.get(
            band_name, (3.0, 15.0, float(rule.min_cash_pct), float(rule.min_cash_pct) + 0.08, 2)
        )
        horizon = Decimal(str(round(float(rng.uniform(h_min, h_max)), 1)))
        liq_floor = max(float(rule.min_cash_pct), float(rng.uniform(l_min, l_max)))
        liquidity_need = Decimal(str(round(liq_floor, 3)))
        max_settle = min(rule.max_settlement_days, max_s)

        total_funding = Decimal(str(round(float(rng.uniform(75_000, 4_500_000)), -2)))

        # Keep an ample settled cash buffer above liquidity floor and seed compliant holdings
        cash_share = min(0.95, float(liquidity_need) + float(rng.uniform(0.05, 0.15)))
        initial_cash = quantize_cents(total_funding * Decimal(str(round(cash_share, 4))))
        investable = total_funding - initial_cash

        # Select eligible non-cash assets for starting portfolio well inside bounds
        eligible = []
        for t in assets.tickers():
            a = assets.get(t)
            if a.is_cash_equivalent:
                continue
            if a.settlement_days > max_settle:
                continue
            if a.is_fixed_income:
                if a.credit_rank > rule.max_credit_rank:
                    continue
                dur_cap = min(rule.max_duration_years, horizon * rule.horizon_duration_multiplier)
                if a.duration_years > dur_cap:
                    continue
            if a.asset_class == "equity" and rule.max_equity_pct <= Decimal("0"):
                continue
            if a.asset_class == "hy_credit" and rule.max_hy_credit_pct <= Decimal("0"):
                continue
            eligible.append(a)

        holdings: dict[str, Decimal] = {}
        if investable > Decimal("1000") and eligible:
            # Allocate safe starter weights respecting max_equity, max_hy, max_single, max_dur
            raw_alloc: dict[str, float] = {}
            eq_budget = float(rule.max_equity_pct) * 0.65
            hy_budget = float(rule.max_hy_credit_pct) * 0.50
            single_cap = float(rule.max_single_asset_pct) * 0.75

            eq_assets = [a for a in eligible if a.asset_class == "equity"]
            hy_assets = [a for a in eligible if a.asset_class == "hy_credit"]
            safe_fi = [
                a
                for a in eligible
                if a.asset_class in {"sovereign_bond", "ig_credit"}
                and a.duration_years <= rule.max_portfolio_duration_years
            ]
            if not safe_fi:
                safe_fi = [a for a in eligible if a.asset_class in {"sovereign_bond", "ig_credit"}]

            rem_share = float(investable / total_funding)
            used = 0.0
            if eq_assets and eq_budget > 0.02:
                per_eq = min(single_cap, eq_budget / len(eq_assets))
                for a in eq_assets:
                    raw_alloc[a.ticker] = per_eq
                    used += per_eq
            if hy_assets and hy_budget > 0.02:
                per_hy = min(single_cap, hy_budget / len(hy_assets))
                for a in hy_assets:
                    raw_alloc[a.ticker] = per_hy
                    used += per_hy
            leftover = max(0.0, rem_share - used)
            if safe_fi and leftover > 0.01:
                per_fi = min(single_cap, leftover / len(safe_fi))
                for a in safe_fi:
                    raw_alloc[a.ticker] = per_fi
                    used += per_fi

            # Put any unallocated investable portion into T0 T-bill (SHV) or keep as cash
            tbills = [assets.get(t) for t in assets.tickers() if assets.get(t).is_cash_equivalent]
            extra_cash_pct = max(0.0, rem_share - used)
            if tbills and extra_cash_pct > 0.02:
                raw_alloc[tbills[0].ticker] = extra_cash_pct * 0.6
                initial_cash = quantize_cents(
                    initial_cash + total_funding * Decimal(str(round(extra_cash_pct * 0.4, 4)))
                )
            else:
                initial_cash = quantize_cents(
                    initial_cash + total_funding * Decimal(str(round(extra_cash_pct, 4)))
                )

            for ticker, weight in raw_alloc.items():
                if weight <= 0:
                    continue
                px = initial_prices[ticker]
                dollars = total_funding * Decimal(str(round(weight, 5)))
                shares = quantize_shares(dollars / px)
                if shares > Decimal("0"):
                    holdings[ticker] = shares

        excluded: tuple[AssetClass, ...] = ()
        if idx % 17 == 0 and band_name in {"moderate", "growth"}:
            excluded = ("hy_credit",)

        custom_eq: Decimal | None = None
        if idx % 13 == 0 and rule.max_equity_pct > Decimal("0.20"):
            custom_eq = rule.max_equity_pct - Decimal("0.05")

        clients.append(
            ClientProfile(
                client_id=f"CLT-{idx + 1:03d}",
                name=f"Client {idx + 1:03d} ({band_name.title()})",
                risk_band=band_name,
                horizon_years=horizon,
                liquidity_need_pct=liquidity_need,
                max_settlement_days=max_settle,
                initial_cash=initial_cash,
                initial_holdings=holdings,
                excluded_asset_classes=excluded,
                custom_max_equity_pct=custom_eq,
            )
        )

    return clients
