"""Dev-only script to materialize bundled sample datasets, clients, and adversarial CSVs."""

from __future__ import annotations

import json
from pathlib import Path

from assets.loader import load_asset_universe
from compliance.loader import load_rules
from market.clock import SimulationClock
from market.generator import generate_sample_clients, generate_synthetic_market
from market.loader import load_market_data


def main() -> None:
    """Materialize bundled sample_market.csv, sample_clients.json, and adversarial CSVs."""
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    assets = load_asset_universe(data_dir / "sample_assets.yaml")
    rules = load_rules(data_dir / "sample_rules.yaml")

    # 1. Bundled sample market data (60 warmup + 504 simulation days = 564 rows)
    normal_df = generate_synthetic_market(assets, n_days=564, seed=42, regime="normal")
    normal_path = data_dir / "sample_market.csv"
    normal_df.to_csv(normal_path, index=False)

    # 2. Adversarial crash scenario (equity + credit shock)
    crash_df = generate_synthetic_market(assets, n_days=564, seed=99, regime="crash")
    crash_df.to_csv(data_dir / "adversarial_crash.csv", index=False)

    # 3. Rate shock scenario (fixed-income duration & credit stress)
    rate_df = generate_synthetic_market(assets, n_days=564, seed=108, regime="rate_shock")
    rate_df.to_csv(data_dir / "adversarial_rate_shock.csv", index=False)

    # 4. Generate 50 distinct clients validated at tick 0 prices
    market = load_market_data(normal_path, assets=assets)
    clock = SimulationClock(market, warmup_ticks=60)
    tick0_raw = clock.current_prices(0)
    tick0_prices = {k: v for k, v in tick0_raw.items() if v is not None}

    clients = generate_sample_clients(assets, rules, tick0_prices, seed=42, count=50)
    clients_payload = {"clients": [c.model_dump(mode="json") for c in clients]}
    (data_dir / "sample_clients.json").write_text(
        json.dumps(clients_payload, indent=2), encoding="utf-8"
    )
    print(f"Generated {len(clients)} clients and {len(normal_df)} market rows in {data_dir}.")


if __name__ == "__main__":
    main()
