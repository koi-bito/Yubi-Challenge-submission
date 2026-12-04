"""Multi-seed benchmark & sequential-vs-parallel speedup harness (Phase 5)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from assets.loader import load_asset_universe
from clients.loader import load_clients
from clients.models import ZERO
from compliance.loader import load_rules
from market.clock import SimulationClock
from market.generator import generate_synthetic_market
from market.loader import MarketData
from sim.runner import run_simulation

SEEDS = (42, 101, 202, 303, 404)


def _df_to_market_data(df_path: Path, assets_path: Path) -> MarketData:
    from market.loader import load_market_data

    assets = load_asset_universe(assets_path)
    return load_market_data(df_path, assets=assets)


def main() -> None:
    """Run 5-seed benchmarks plus workers=1 vs workers=4 speedup measurement."""
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = load_asset_universe(data_dir / "sample_assets.yaml")
    rules = load_rules(data_dir / "sample_rules.yaml")
    clients = load_clients(data_dir / "sample_clients.json")

    seed_summaries = []
    for seed in SEEDS:
        df = generate_synthetic_market(
            assets=assets,
            n_days=564,
            seed=seed,
            regime="normal",
            start_date=date(2024, 1, 2),
        )
        csv_path = out_dir / f"bench_seed_{seed}.csv"
        df.to_csv(csv_path, index=False)
        market = _df_to_market_data(csv_path, data_dir / "sample_assets.yaml")
        clock = SimulationClock(market, warmup_ticks=60)

        res = run_simulation(
            clock=clock,
            clients=clients,
            assets=assets,
            rules=rules,
            run_id=f"bench-seed-{seed}",
            workers=4,
            checkpoint_every=50,
            output_dir=out_dir,
        )
        s = res.summary
        assert s.active_breach_count == 0
        assert s.unresolved_breach_count == 0
        assert s.double_fill_count == 0
        assert s.max_conservation_error == ZERO
        seed_summaries.append(s)
        print(
            f"Seed {seed}: Ret={s.system_stats.annualized_return:.2%}, "
            f"Sharpe={s.system_stats.sharpe_ratio:.3f} "
            f"vs SuitBH={s.suitability_baseline.sharpe_ratio:.3f}, "
            f"Sortino={s.system_stats.sortino_ratio:.3f}, "
            f"Wall={s.wall_time_sec:.2f}s, p99={s.latency_p99_ms:.3f}ms"
        )

    # Sequential (workers=1) vs Parallel (workers=4) speedup on seed 42
    market42 = _df_to_market_data(out_dir / "bench_seed_42.csv", data_dir / "sample_assets.yaml")
    clock42 = SimulationClock(market42, warmup_ticks=60)
    seq_res = run_simulation(
        clock=clock42,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id="bench-seq-42",
        workers=1,
        checkpoint_every=50,
        output_dir=out_dir,
    )
    par_42 = seed_summaries[0]
    speedup = seq_res.summary.wall_time_sec / par_42.wall_time_sec

    def _ms(vals: list[float]) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return (float(np.mean(arr)), float(np.std(arr, ddof=1)))

    agg = {
        "seeds": list(SEEDS),
        "system_ann_return": _ms([s.system_stats.annualized_return for s in seed_summaries]),
        "system_sharpe": _ms([s.system_stats.sharpe_ratio for s in seed_summaries]),
        "system_sortino": _ms([s.system_stats.sortino_ratio for s in seed_summaries]),
        "system_max_dd": _ms([s.system_stats.max_drawdown for s in seed_summaries]),
        "system_calmar": _ms([s.system_stats.calmar_ratio for s in seed_summaries]),
        "suitability_bh_return": _ms(
            [s.suitability_baseline.annualized_return for s in seed_summaries]
        ),
        "suitability_bh_sharpe": _ms([s.suitability_baseline.sharpe_ratio for s in seed_summaries]),
        "suitability_bh_sortino": _ms(
            [s.suitability_baseline.sortino_ratio for s in seed_summaries]
        ),
        "suitability_bh_max_dd": _ms([s.suitability_baseline.max_drawdown for s in seed_summaries]),
        "equal_weight_bh_return": _ms(
            [s.equal_weight_baseline.annualized_return for s in seed_summaries]
        ),
        "equal_weight_bh_sharpe": _ms(
            [s.equal_weight_baseline.sharpe_ratio for s in seed_summaries]
        ),
        "equal_weight_bh_max_dd": _ms(
            [s.equal_weight_baseline.max_drawdown for s in seed_summaries]
        ),
        "veto_rate": _ms([s.compliance_veto_rate for s in seed_summaries]),
        "fee_drag_pct": _ms([s.turnover_fee_drag_pct for s in seed_summaries]),
        "p50_ms": _ms([s.latency_p50_ms for s in seed_summaries]),
        "p95_ms": _ms([s.latency_p95_ms for s in seed_summaries]),
        "p99_ms": _ms([s.latency_p99_ms for s in seed_summaries]),
        "par_throughput": _ms([s.throughput_client_ticks_per_sec for s in seed_summaries]),
        "seq_wall_sec_seed42": seq_res.summary.wall_time_sec,
        "par_wall_sec_seed42": par_42.wall_time_sec,
        "seq_throughput_seed42": seq_res.summary.throughput_client_ticks_per_sec,
        "parallel_speedup": speedup,
        "total_client_ticks_tested": sum(s.total_clients * s.total_ticks for s in seed_summaries),
        "total_breaches": sum(
            s.active_breach_count + s.unresolved_breach_count for s in seed_summaries
        ),
    }
    report_path = out_dir / "benchmark_5seeds.json"
    report_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"\nSaved aggregate 5-seed benchmark report to {report_path}")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
