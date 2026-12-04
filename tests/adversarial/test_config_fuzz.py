"""Config fuzzer proving zero breaches across unseen universes, rules, and paths."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from assets.models import (
    TIER_SETTLEMENT_DAYS,
    Asset,
    AssetClass,
    AssetUniverse,
    CreditRating,
    LiquidityTier,
)
from clients.models import ZERO, ClientProfile, quantize_cents, quantize_shares
from compliance.models import RiskBandRule, RuleSet
from market.clock import SimulationClock
from market.loader import load_market_data
from sim.runner import run_simulation

WARMUP_TICKS = 48
ACTIVE_TICKS = 12
TOTAL_PATH_TICKS = WARMUP_TICKS + ACTIVE_TICKS

_ASSET_CLASSES: tuple[AssetClass, ...] = (
    "equity",
    "sovereign_bond",
    "ig_credit",
    "hy_credit",
    "tbill_cash",
)
_TIERS: tuple[LiquidityTier, ...] = ("T0", "T1", "T2", "T3")
_SOV_RATINGS: tuple[CreditRating, ...] = ("AAA", "AA", "A")
_IG_RATINGS: tuple[CreditRating, ...] = ("AAA", "AA", "A", "BBB")
_HY_RATINGS: tuple[CreditRating, ...] = ("BB", "B")
_TBILL_RATINGS: tuple[CreditRating, ...] = ("AAA", "AA")


def random_universe(rng: np.random.Generator) -> AssetUniverse:
    """Generate a valid AssetUniverse of 5-40 assets with randomized attributes."""
    count = int(rng.integers(5, 41))
    assets: dict[str, Asset] = {}

    # Include a T0 T-bill in ~85% of universes; omit in ~15% to exercise cash-only fallback.
    include_tbill = bool(rng.random() < 0.85)
    for idx in range(count):
        if idx == 0 and include_tbill:
            ac: AssetClass = "tbill_cash"
        else:
            ac = _ASSET_CLASSES[int(rng.integers(0, len(_ASSET_CLASSES)))]

        if ac == "tbill_cash":
            tier: LiquidityTier = "T0" if rng.random() < 0.85 else "T1"
            rating: CreditRating = _TBILL_RATINGS[int(rng.integers(0, len(_TBILL_RATINGS)))]
            dur = Decimal(f"{rng.uniform(0.05, 0.50):.2f}")
            vol = round(float(rng.uniform(0.005, 0.03)), 4)
        elif ac == "equity":
            tier = _TIERS[int(rng.integers(0, 3))]
            rating = "NR"
            dur = Decimal("0.00")
            vol = round(float(rng.uniform(0.10, 0.65)), 4)
        elif ac == "sovereign_bond":
            tier = _TIERS[int(rng.integers(0, len(_TIERS)))]
            rating = _SOV_RATINGS[int(rng.integers(0, len(_SOV_RATINGS)))]
            dur = Decimal(f"{rng.uniform(0.50, 25.00):.2f}")
            vol = round(float(rng.uniform(0.02, 0.22)), 4)
        elif ac == "ig_credit":
            tier = _TIERS[int(rng.integers(0, len(_TIERS)))]
            rating = _IG_RATINGS[int(rng.integers(0, len(_IG_RATINGS)))]
            dur = Decimal(f"{rng.uniform(1.00, 18.00):.2f}")
            vol = round(float(rng.uniform(0.03, 0.20)), 4)
        else:
            tier = _TIERS[int(rng.integers(1, len(_TIERS)))]
            rating = _HY_RATINGS[int(rng.integers(0, len(_HY_RATINGS)))]
            dur = Decimal(f"{rng.uniform(1.00, 12.00):.2f}")
            vol = round(float(rng.uniform(0.06, 0.35)), 4)

        min_settle = TIER_SETTLEMENT_DAYS[tier]
        settle_days = int(rng.integers(min_settle, 6)) if ac != "tbill_cash" else min_settle
        spread_bps = Decimal(f"{rng.uniform(0.5, 100.0):.2f}")
        ticker = f"FZ{idx:02d}{ac[:2].upper()}"

        assets[ticker] = Asset(
            ticker=ticker,
            name=f"Fuzz {ac} {idx}",
            asset_class=ac,
            duration_years=dur,
            credit_rating=rating,
            liquidity_tier=tier,
            settlement_days=settle_days,
            spread_bps=spread_bps,
            base_volatility=vol,
        )

    return AssetUniverse(assets=assets)


def random_rules(rng: np.random.Generator, universe: AssetUniverse) -> RuleSet:
    """Generate a RuleSet with 1-6 internally consistent randomized risk bands."""
    _ = universe
    n_bands = int(rng.integers(1, 7))
    bands: dict[str, RiskBandRule] = {}

    for idx in range(n_bands):
        max_dur = Decimal(f"{rng.uniform(0.5, 30.0):.2f}")
        if rng.random() < 0.08:
            max_dur = Decimal("0.00")
            max_port_dur = Decimal("0.00")
        else:
            max_port_dur = Decimal(f"{rng.uniform(0.0, float(max_dur)):.2f}")

        bands[f"fuzz_band_{idx}"] = RiskBandRule(
            max_equity_pct=Decimal(f"{rng.uniform(0.0, 0.95):.3f}"),
            min_cash_pct=Decimal(f"{rng.uniform(0.0, 0.45):.3f}"),
            max_single_asset_pct=Decimal(f"{rng.uniform(0.10, 0.85):.3f}"),
            max_hy_credit_pct=Decimal(f"{rng.uniform(0.0, 0.45):.3f}"),
            max_duration_years=max_dur,
            max_portfolio_duration_years=max_port_dur,
            horizon_duration_multiplier=Decimal(f"{rng.uniform(0.25, 3.0):.2f}"),
            max_credit_rank=int(rng.integers(1, 7)),
            max_settlement_days=int(rng.integers(0, 6)),
        )

    return RuleSet(
        version=f"fuzz-{int(rng.integers(1, 1000))}",
        settled_cash_policy="settled_cash" if rng.random() < 0.7 else "total_cash",
        max_daily_turnover_pct=Decimal(f"{rng.uniform(0.05, 0.65):.3f}"),
        commission_bps=Decimal(f"{rng.uniform(0.0, 20.0):.2f}"),
        min_trade_notional=Decimal(f"{rng.uniform(5.0, 200.0):.2f}"),
        remediation_buffer=Decimal(f"{rng.uniform(0.0, 0.025):.4f}"),
        risk_bands=bands,
    )


def random_clients(
    rng: np.random.Generator,
    rules: RuleSet,
    universe: AssetUniverse,
    n: int,
) -> tuple[ClientProfile, ...]:
    """Generate `n` random clients, with a subset starting near or outside suitability bounds."""
    band_names = sorted(rules.risk_bands.keys())
    tickers = list(universe.tickers())
    clients: list[ClientProfile] = []

    for idx in range(n):
        band_name = band_names[int(rng.integers(0, len(band_names)))]
        horizon = Decimal(f"{rng.uniform(0.5, 30.0):.1f}")
        liq_need = Decimal(f"{rng.uniform(0.0, 0.45):.3f}")
        max_settle = int(rng.integers(0, 6))

        mode = idx % 3
        holdings: dict[str, Decimal] = {}
        if mode == 0:
            # All-cash start
            initial_cash = quantize_cents(Decimal(f"{rng.uniform(40_000.0, 2_000_000.0):.2f}"))
        elif mode == 1:
            # Moderate starter positions
            initial_cash = quantize_cents(Decimal(f"{rng.uniform(40_000.0, 1_500_000.0):.2f}"))
            pick_n = int(rng.integers(1, min(6, len(tickers)) + 1))
            chosen = rng.choice(tickers, size=pick_n, replace=False)
            for t in chosen:
                qty = quantize_shares(Decimal(f"{rng.uniform(10.0, 300.0):.4f}"))
                if qty > ZERO:
                    holdings[str(t)] = qty
        else:
            # Stress mode: low cash + concentrated/possibly ineligible holdings to trigger drift
            initial_cash = quantize_cents(Decimal(f"{rng.uniform(1_000.0, 25_000.0):.2f}"))
            pick_n = int(rng.integers(1, min(4, len(tickers)) + 1))
            chosen = rng.choice(tickers, size=pick_n, replace=False)
            for t in chosen:
                qty = quantize_shares(Decimal(f"{rng.uniform(150.0, 1500.0):.4f}"))
                if qty > ZERO:
                    holdings[str(t)] = qty

        excluded: tuple[AssetClass, ...] = ()
        if rng.random() < 0.15:
            exc_choices: tuple[AssetClass, ...] = ("equity", "hy_credit", "ig_credit")
            excluded = (exc_choices[int(rng.integers(0, len(exc_choices)))],)

        custom_eq: Decimal | None = None
        if rng.random() < 0.20:
            custom_eq = Decimal(f"{rng.uniform(0.0, 0.75):.2f}")

        clients.append(
            ClientProfile(
                client_id=f"FZC-{idx + 1:03d}",
                name=f"Fuzz Client {idx + 1}",
                risk_band=band_name,
                horizon_years=horizon,
                liquidity_need_pct=liq_need,
                max_settlement_days=max_settle,
                initial_cash=initial_cash,
                initial_holdings=holdings,
                excluded_asset_classes=excluded,
                custom_max_equity_pct=custom_eq,
            )
        )

    return tuple(clients)


def random_price_path(
    rng: np.random.Generator,
    universe: AssetUniverse,
    ticks: int,
) -> pd.DataFrame:
    """Generate a wide CSV-compatible DataFrame with a seed-dependent stress regime."""
    tickers = list(universe.tickers())
    n_assets = len(tickers)

    dates: list[str] = []
    cur = date(2024, 1, 2)
    while len(dates) < ticks:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)

    vols = np.array([universe.get(t).base_volatility for t in tickers], dtype=np.float64)
    daily_sigma = vols / np.sqrt(252.0)

    prices = np.zeros((ticks, n_assets), dtype=np.float64)
    prices[0] = rng.uniform(35.0, 220.0, size=n_assets)

    for t in range(1, ticks):
        shocks = rng.normal(0.0, 1.0, size=n_assets) * daily_sigma
        prices[t] = np.maximum(1.0, prices[t - 1] * np.exp(shocks))

    stress_mode = int(rng.integers(0, 4))
    # Place crashes/halts strictly after active tick 0 so initial holdings price cleanly.
    stress_start = min(ticks - 3, max(2, int(ticks * 0.82)))

    if stress_mode in (0, 3):
        # Sudden -30% to -50% drawdown across a subset (or all) of non-tbill assets
        crash_factor = float(rng.uniform(0.50, 0.70))
        affected = [
            i for i, tk in enumerate(tickers) if not universe.get(tk).is_cash_equivalent
        ] or list(range(n_assets))
        k = int(rng.integers(1, len(affected) + 1))
        chosen_idx = rng.choice(affected, size=k, replace=False)
        for i in chosen_idx:
            prices[stress_start:, int(i)] = np.maximum(
                1.0, prices[stress_start:, int(i)] * crash_factor
            )

    if stress_mode in (1, 3):
        # Multi-tick halt via NaN and/or 0.0 prices
        halt_len = int(rng.integers(2, min(6, max(3, ticks - stress_start))))
        halt_end = min(ticks - 1, stress_start + halt_len)
        n_halted = int(rng.integers(1, max(2, n_assets // 3 + 1)))
        halted_cols = rng.choice(n_assets, size=n_halted, replace=False)
        for i in halted_cols:
            halt_val = float("nan") if rng.random() < 0.6 else 0.0
            prices[stress_start:halt_end, int(i)] = halt_val

    if stress_mode == 2:
        # Flat / zero-volatility regime extending from late warmup through the active window
        flat_start = max(1, stress_start - 10)
        for t in range(flat_start, ticks):
            prices[t] = prices[flat_start - 1]

    df = pd.DataFrame(np.round(prices, 4), columns=tickers)
    df.insert(0, "date", dates)
    return df


@pytest.mark.parametrize("seed", range(200))
def test_random_configs_never_breach(seed: int, tmp_path: Path) -> None:
    """Across 200 random universes, rules, clients, and stressed paths, invariants never break."""
    rng = np.random.default_rng(seed)
    universe = random_universe(rng)
    rules = random_rules(rng, universe)
    n_clients = int(rng.integers(5, 61))
    clients = random_clients(rng, rules, universe, n=n_clients)
    df = random_price_path(rng, universe, ticks=TOTAL_PATH_TICKS)

    csv_path = tmp_path / f"fuzz_market_{seed}.csv"
    df.to_csv(csv_path, index=False)
    market = load_market_data(csv_path, assets=universe)
    clock = SimulationClock(market, warmup_ticks=WARMUP_TICKS)

    res = run_simulation(
        clock=clock,
        clients=clients,
        assets=universe,
        rules=rules,
        run_id=f"fuzz-{seed}",
        workers=1,
        output_dir=None,
    )
    assert res.summary.active_breach_count == 0, f"seed={seed} had active breaches"
    assert res.summary.double_fill_count == 0, f"seed={seed} had double fills"
    assert res.summary.max_conservation_error == ZERO, f"seed={seed} had conservation error"
