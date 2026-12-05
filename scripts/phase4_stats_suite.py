"""Phase 4 Statistical Suite: JK-Memmel, Ledoit-Wolf, Bootstrap, DSR, Null, Cost Sensitivity."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.optimizer import OptimizerConfig  # noqa: E402
from assets.loader import load_asset_universe  # noqa: E402
from assets.models import AssetUniverse  # noqa: E402
from clients.loader import load_clients  # noqa: E402
from clients.models import ClientProfile  # noqa: E402
from compliance.loader import load_rules  # noqa: E402
from compliance.models import RuleSet  # noqa: E402
from market.clock import SimulationClock  # noqa: E402
from market.generator import generate_synthetic_market  # noqa: E402
from market.loader import market_data_from_dataframe  # noqa: E402
from sim.evaluation import (  # noqa: E402
    DEV_SEEDS,
    SeedEvaluationRecord,
    paired_report_to_dict,
    run_paired_seed_suite,
    summarize_paired_suite,
)
from sim.metrics import compute_baseline_curves, compute_nav_stats  # noqa: E402
from sim.runner import run_simulation  # noqa: E402
from sim.stats import (  # noqa: E402
    deflated_sharpe_ratio,
    jobson_korkie_memmel,
    ledoit_wolf_sharpe_test,
    nav_to_returns,
    permute_market_returns,
    stationary_bootstrap_paired,
)


def _run_null_seed_worker(
    args: tuple[
        int,
        AssetUniverse,
        tuple[ClientProfile, ...],
        RuleSet,
        float | None,
        OptimizerConfig,
    ],
) -> dict[str, Any]:
    seed, assets, clients, rules, zero_drift, opt_cfg = args
    raw_df = generate_synthetic_market(
        assets=assets,
        n_days=564,
        seed=seed,
        regime="normal",
        start_date=date(2024, 1, 2),
    )
    null_df = permute_market_returns(
        raw_df,
        seed=10_000 + seed,
        zero_excess_drift_annual=zero_drift,
    )
    md = market_data_from_dataframe(null_df, assets=assets)
    clock = SimulationClock(md, warmup_ticks=60)
    res = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id=f"null-s{seed}",
        workers=1,
        checkpoint_every=0,
        output_dir=None,
        optimizer_config=opt_cfg,
    )
    _, suit_curves = compute_baseline_curves(clock, clients, assets, rules)
    sys_curves = [[float(x) for x in res.nav_history[c.client_id]] for c in clients]
    agg_sys = [float(sum(sys_curves[c][t] for c in range(len(clients)))) for t in range(504)]
    agg_suit = [float(sum(suit_curves[c][t] for c in range(len(clients)))) for t in range(504)]
    st_sys = compute_nav_stats([agg_sys])
    st_suit = compute_nav_stats([agg_suit])
    s = res.summary
    return {
        "seed": seed,
        "sys_ret": s.system_stats.annualized_return,
        "suit_ret": s.suitability_baseline.annualized_return,
        "sys_sharpe": s.system_stats.sharpe_ratio,
        "suit_sharpe": s.suitability_baseline.sharpe_ratio,
        "agg_sys_sharpe": st_sys.sharpe_ratio,
        "agg_suit_sharpe": st_suit.sharpe_ratio,
        "fee_ann_pct": s.turnover_fee_drag_pct / 2.0,
        "breaches": s.active_breach_count + s.unresolved_breach_count,
    }


def _flat_cost_assets_and_rules(
    assets: AssetUniverse,
    rules: RuleSet,
    total_bps: Decimal,
) -> tuple[AssetUniverse, RuleSet]:
    """Return copy of assets & rules charging an exact flat total_bps per trade."""
    new_assets = {
        tk: a.model_copy(update={"spread_bps": Decimal("0.0")}) for tk, a in assets.assets.items()
    }
    return (
        AssetUniverse(assets=new_assets),
        rules.model_copy(update={"commission_bps": total_bps}),
    )


def main() -> None:
    """Execute full Phase 4 statistical suite on frozen dev configuration (seeds 1..30)."""
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    exp_dir = root / "outputs" / "experiments"
    diag_dir = root / "outputs" / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    assets = load_asset_universe(data_dir / "sample_assets.yaml")
    rules = load_rules(data_dir / "sample_rules.yaml")
    clients = load_clients(data_dir / "sample_clients.json")
    frozen_cfg = OptimizerConfig()  # P3_global_invvol_novt frozen defaults

    p1_raw = json.loads((diag_dir / "phase1_paired_baseline.json").read_text(encoding="utf-8"))
    p1_records = [SeedEvaluationRecord.model_validate(r) for r in p1_raw["per_seed"]]

    p3_raw = json.loads((exp_dir / "p3_global_invvol_novt.json").read_text(encoding="utf-8"))
    final_records = [SeedEvaluationRecord.model_validate(r) for r in p3_raw["per_seed"]]

    r_sys = [nav_to_returns(r.agg_system_nav) for r in final_records]
    r_bh = [nav_to_returns(r.agg_suitability_nav) for r in final_records]
    r_p1 = [nav_to_returns(r.agg_system_nav) for r in p1_records]

    # 1. Jobson-Korkie-Memmel & Ledoit-Wolf (Final vs SuitBH, Final vs Phase 1)
    jkm_bh = jobson_korkie_memmel(np.concatenate(r_sys), np.concatenate(r_bh))
    lw_hac_bh, lw_boot_bh = ledoit_wolf_sharpe_test(r_sys, r_bh, n_boot=2000, seed=42)

    jkm_p1 = jobson_korkie_memmel(np.concatenate(r_sys), np.concatenate(r_p1))
    lw_hac_p1, lw_boot_p1 = ledoit_wolf_sharpe_test(r_sys, r_p1, n_boot=2000, seed=42)

    # 2. Politis-Romano Stationary Bootstrap
    sb_bh = stationary_bootstrap_paired(r_sys, r_bh, expected_block_len=10.0, n_boot=2000, seed=42)
    sb_p1 = stationary_bootstrap_paired(r_sys, r_p1, expected_block_len=10.0, n_boot=2000, seed=42)

    # 3. Bailey & Lopez de Prado Deflated Sharpe Ratio across all logged dev trials
    trial_log: list[dict[str, Any]] = json.loads(
        (exp_dir / "trial_log.json").read_text(encoding="utf-8")
    )
    # Use aggregate-book mean Sharpe per trial so frequency matches pooled daily aggregate returns
    trial_agg_sharpes = [
        float(np.mean(t["agg_system_sharpes"])) for t in trial_log if t.get("agg_system_sharpes")
    ]
    trial_delta_sharpes = [
        float(t["delta_agg_sharpe_mean"]) for t in trial_log if "delta_agg_sharpe_mean" in t
    ]
    rf_daily = 0.044 / 252.0
    ex_sys = np.concatenate(r_sys) - rf_daily
    ex_active_bh = np.concatenate(r_sys) - np.concatenate(r_bh)
    ex_active_p1 = np.concatenate(r_sys) - np.concatenate(r_p1)

    dsr_abs = deflated_sharpe_ratio(ex_sys, trial_agg_sharpes)
    dsr_vs_p1 = deflated_sharpe_ratio(ex_active_p1, trial_delta_sharpes)
    dsr_vs_bh = deflated_sharpe_ratio(ex_active_bh, trial_delta_sharpes)

    print("=== Phase 4 Statistical Tests (Frozen Dev Seeds 1..30, 15,090 paired days) ===")
    print(f"Trials logged for DSR: N={len(trial_agg_sharpes)}")
    print("\n-- Final System vs. Suitability Static BH --")
    print(
        f"  {jkm_bh.method}: dSh={jkm_bh.delta_sharpe_ann:+.4f}, "
        f"z={jkm_bh.stat:.3f}, p={jkm_bh.p_value:.4f}"
    )
    print(
        f"  {lw_hac_bh.method}: dSh={lw_hac_bh.delta_sharpe_ann:+.4f}, "
        f"z={lw_hac_bh.stat:.3f}, p={lw_hac_bh.p_value:.4f}"
    )
    print(f"  {lw_boot_bh.method}: p={lw_boot_bh.p_value:.4f}")
    print(
        f"  Stationary Bootstrap (b=10): dSh={sb_bh.delta_sharpe_mean:+.4f} "
        f"[{sb_bh.delta_sharpe_ci95[0]:+.4f}, {sb_bh.delta_sharpe_ci95[1]:+.4f}], "
        f"dRet={sb_bh.delta_return_mean:+.3%} "
        f"[{sb_bh.delta_return_ci95[0]:+.3%}, {sb_bh.delta_return_ci95[1]:+.3%}]"
    )

    print("\n-- Final System vs. Phase 1 Original System --")
    print(
        f"  {jkm_p1.method}: dSh={jkm_p1.delta_sharpe_ann:+.4f}, "
        f"z={jkm_p1.stat:.3f}, p={jkm_p1.p_value:.4f}"
    )
    print(
        f"  {lw_hac_p1.method}: dSh={lw_hac_p1.delta_sharpe_ann:+.4f}, "
        f"z={lw_hac_p1.stat:.3f}, p={lw_hac_p1.p_value:.4f}"
    )
    print(f"  {lw_boot_p1.method}: p={lw_boot_p1.p_value:.4f}")
    print(
        f"  Stationary Bootstrap (b=10): dSh={sb_p1.delta_sharpe_mean:+.4f} "
        f"[{sb_p1.delta_sharpe_ci95[0]:+.4f}, {sb_p1.delta_sharpe_ci95[1]:+.4f}], "
        f"dRet={sb_p1.delta_return_mean:+.3%} "
        f"[{sb_p1.delta_return_ci95[0]:+.3%}, {sb_p1.delta_return_ci95[1]:+.3%}]"
    )
    print("\n-- Bailey & Lopez de Prado Deflated Sharpe Ratio --")
    print(
        f"  Absolute System DSR (N={dsr_abs.n_trials}, SR0={dsr_abs.sr0_threshold_ann:.3f}): "
        f"SR={dsr_abs.observed_sharpe_ann:.3f}, skew={dsr_abs.skewness:.3f}, "
        f"kurt={dsr_abs.kurtosis_raw:.2f}, DSR={dsr_abs.dsr:.4f}"
    )
    print(
        f"  Active Improvement vs Phase 1 (IR={dsr_vs_p1.observed_sharpe_ann:.3f}): "
        f"PSR={dsr_vs_p1.dsr:.4f}"
    )

    # 4. Null Tests across 30 dev seeds
    print("\nRunning Phase 4 Null Tests (time-shuffle and zero-excess-drift shuffle, 30 seeds)...")
    t0 = time.perf_counter()
    null_results: dict[str, Any] = {}
    for label, drift in (("time_shuffle", None), ("zero_drift_shuffle", 0.044)):
        tasks = [(s, assets, clients, rules, drift, frozen_cfg) for s in DEV_SEEDS]
        with ProcessPoolExecutor(max_workers=12) as pool:
            rows = list(pool.map(_run_null_seed_worker, tasks))
        mean_sys_sh = float(np.mean([x["sys_sharpe"] for x in rows]))
        mean_suit_sh = float(np.mean([x["suit_sharpe"] for x in rows]))
        mean_sys_ret = float(np.mean([x["sys_ret"] for x in rows]))
        mean_suit_ret = float(np.mean([x["suit_ret"] for x in rows]))
        mean_fee = float(np.mean([x["fee_ann_pct"] for x in rows]))
        breaches = sum(int(x["breaches"]) for x in rows)
        null_results[label] = {
            "sys_ret": mean_sys_ret,
            "suit_ret": mean_suit_ret,
            "delta_ret": mean_sys_ret - mean_suit_ret,
            "sys_sharpe": mean_sys_sh,
            "suit_sharpe": mean_suit_sh,
            "delta_sharpe": mean_sys_sh - mean_suit_sh,
            "fee_ann_pct": mean_fee,
            "total_breaches": breaches,
            "per_seed": rows,
        }
        print(
            f"  Null[{label:18s}]: SysRet={mean_sys_ret:.2%} vs SuitBH={mean_suit_ret:.2%} | "
            f"SysSh={mean_sys_sh:.4f} vs SuitBH={mean_suit_sh:.4f} "
            f"(dSh={mean_sys_sh - mean_suit_sh:+.4f}) | "
            f"Fee={mean_fee:.3f}%/yr | Breaches={breaches}"
        )
    print(f"Null tests finished in {time.perf_counter() - t0:.1f}s.")

    # 5. Cost Sensitivity Analysis at 2.5, 5.0, and 10.0 bps flat cost per trade
    print("\nRunning Transaction Cost Sensitivity (2.5, 5.0, 10.0 bps across 30 dev seeds)...")
    t1 = time.perf_counter()
    sens_results: dict[str, Any] = {}
    for bps in ("2.5", "5.0", "10.0"):
        c_assets, c_rules = _flat_cost_assets_and_rules(assets, rules, Decimal(bps))
        recs, summ = run_paired_seed_suite(
            assets=c_assets,
            clients=clients,
            rules=c_rules,
            seeds=DEV_SEEDS,
            regime="normal",
            max_workers=12,
            optimizer_config=frozen_cfg,
        )
        sens_results[f"{bps}_bps"] = paired_report_to_dict(recs, summ)["summary"]
        print(
            f"  Cost={bps:>4s} bps: SysRet={summ.system_return.mean:.2%} | "
            f"SysSharpe={summ.system_sharpe.mean:.4f} | "
            f"dSharpe={summ.delta_sharpe.mean:+.4f} (p={summ.delta_sharpe.p_value:.4f}) | "
            f"Fee={summ.fee_drag_ann_pct.mean:.3f}%/yr | InvZero={summ.all_invariants_zero}"
        )
    print(f"Sensitivity sweep finished in {time.perf_counter() - t1:.1f}s.")

    _ = summarize_paired_suite
    report = {
        "dev_seeds": list(DEV_SEEDS),
        "frozen_config": frozen_cfg.model_dump(mode="json"),
        "n_trials_logged": len(trial_agg_sharpes),
        "vs_suitability_bh": {
            "jkm": jkm_bh.model_dump(mode="json"),
            "ledoit_wolf_hac": lw_hac_bh.model_dump(mode="json"),
            "ledoit_wolf_boot": lw_boot_bh.model_dump(mode="json"),
            "stationary_bootstrap": sb_bh.model_dump(mode="json"),
            "dsr_active": dsr_vs_bh.model_dump(mode="json"),
        },
        "vs_phase1_system": {
            "jkm": jkm_p1.model_dump(mode="json"),
            "ledoit_wolf_hac": lw_hac_p1.model_dump(mode="json"),
            "ledoit_wolf_boot": lw_boot_p1.model_dump(mode="json"),
            "stationary_bootstrap": sb_p1.model_dump(mode="json"),
            "dsr_active": dsr_vs_p1.model_dump(mode="json"),
        },
        "dsr_system_absolute": dsr_abs.model_dump(mode="json"),
        "null_tests": null_results,
        "cost_sensitivity": sens_results,
    }
    out_path = diag_dir / "phase4_stats_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 statistical suite report to {out_path}")


if __name__ == "__main__":
    main()
