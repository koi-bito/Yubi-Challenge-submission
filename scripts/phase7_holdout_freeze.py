"""Phase 7 Frozen Held-Out Evaluation on unseen seeds 1000..1029 + full statistical suite."""

from __future__ import annotations

import json
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.optimizer import OptimizerConfig  # noqa: E402
from assets.loader import load_asset_universe  # noqa: E402
from clients.loader import load_clients  # noqa: E402
from compliance.loader import load_rules  # noqa: E402
from sim.evaluation import (  # noqa: E402
    HOLDOUT_SEEDS,
    paired_report_to_dict,
    run_paired_seed_suite,
)
from sim.stats import (  # noqa: E402
    deflated_sharpe_ratio,
    jobson_korkie_memmel,
    ledoit_wolf_sharpe_test,
    nav_to_returns,
    stationary_bootstrap_paired,
)


def main() -> None:
    """Run one-shot frozen evaluation on held-out seeds 1000..1029."""
    data_dir = ROOT / "data"
    exp_dir = ROOT / "outputs" / "experiments"
    diag_dir = ROOT / "outputs" / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    assets = load_asset_universe(data_dir / "sample_assets.yaml")
    rules = load_rules(data_dir / "sample_rules.yaml")
    clients = load_clients(data_dir / "sample_clients.json")
    frozen_cfg = OptimizerConfig()

    print(
        f"Running FROZEN Phase 7 held-out evaluation across {len(HOLDOUT_SEEDS)} "
        "unseen seeds (1000..1029)..."
    )
    t0 = time.perf_counter()
    records, summary = run_paired_seed_suite(
        assets=assets,
        clients=clients,
        rules=rules,
        seeds=HOLDOUT_SEEDS,
        regime="normal",
        max_workers=12,
        allow_holdout=True,
        optimizer_config=frozen_cfg,
    )
    elapsed = time.perf_counter() - t0

    r_sys = [nav_to_returns(r.agg_system_nav) for r in records]
    r_bh = [nav_to_returns(r.agg_suitability_nav) for r in records]

    jkm_bh = jobson_korkie_memmel(np.concatenate(r_sys), np.concatenate(r_bh))
    lw_hac_bh, lw_boot_bh = ledoit_wolf_sharpe_test(r_sys, r_bh, n_boot=2000, seed=42)
    sb_bh = stationary_bootstrap_paired(r_sys, r_bh, expected_block_len=10.0, n_boot=2000, seed=42)

    # Also compare frozen system vs Phase 1 legacy system on identical held-out seeds
    legacy_cfg = OptimizerConfig(
        deadband_pct=Decimal("0.035"),
        rel_band_pct=Decimal("0"),
        cash_sweep_band_pct=None,
        min_trade_nav_pct=Decimal("0"),
        spread_band_multiplier=Decimal("0"),
        rebalance_to_edge_frac=Decimal("0"),
        enable_batch_netting=False,
        sweep_excess_cash_to_tbill=False,
        strategy_mode="legacy_momentum",
        target_vol_mult=None,
    )
    p1_holdout_recs, p1_holdout_sum = run_paired_seed_suite(
        assets=assets,
        clients=clients,
        rules=rules,
        seeds=HOLDOUT_SEEDS,
        regime="normal",
        max_workers=12,
        allow_holdout=True,
        optimizer_config=legacy_cfg,
    )
    r_p1 = [nav_to_returns(r.agg_system_nav) for r in p1_holdout_recs]
    jkm_p1 = jobson_korkie_memmel(np.concatenate(r_sys), np.concatenate(r_p1))
    lw_hac_p1, lw_boot_p1 = ledoit_wolf_sharpe_test(r_sys, r_p1, n_boot=2000, seed=42)
    sb_p1 = stationary_bootstrap_paired(r_sys, r_p1, expected_block_len=10.0, n_boot=2000, seed=42)

    trial_log: list[dict[str, Any]] = json.loads(
        (exp_dir / "trial_log.json").read_text(encoding="utf-8")
    )
    trial_agg_sharpes = [
        float(np.mean(t["agg_system_sharpes"])) for t in trial_log if t.get("agg_system_sharpes")
    ]
    trial_delta_sharpes = [
        float(t["delta_agg_sharpe_mean"]) for t in trial_log if "delta_agg_sharpe_mean" in t
    ]
    rf_daily = 0.044 / 252.0
    dsr_abs = deflated_sharpe_ratio(np.concatenate(r_sys) - rf_daily, trial_agg_sharpes)
    dsr_vs_p1 = deflated_sharpe_ratio(
        np.concatenate(r_sys) - np.concatenate(r_p1), trial_delta_sharpes
    )

    eq_bh_ret = float(np.mean([r.equal_weight_baseline.annualized_return for r in records]))
    eq_bh_ret_std = float(
        np.std([r.equal_weight_baseline.annualized_return for r in records], ddof=1)
    )
    eq_bh_sh = float(np.mean([r.equal_weight_baseline.sharpe_ratio for r in records]))
    eq_bh_sh_std = float(np.std([r.equal_weight_baseline.sharpe_ratio for r in records], ddof=1))
    eq_bh_dd = float(np.mean([r.equal_weight_baseline.max_drawdown for r in records]))
    eq_bh_dd_std = float(np.std([r.equal_weight_baseline.max_drawdown for r in records], ddof=1))

    sys_sortino = float(np.mean([r.system_stats.sortino_ratio for r in records]))
    sys_sortino_std = float(np.std([r.system_stats.sortino_ratio for r in records], ddof=1))
    sys_calmar = float(np.mean([r.system_stats.calmar_ratio for r in records]))
    sys_calmar_std = float(np.std([r.system_stats.calmar_ratio for r in records], ddof=1))
    suit_sortino = float(np.mean([r.suitability_baseline.sortino_ratio for r in records]))
    suit_sortino_std = float(
        np.std([r.suitability_baseline.sortino_ratio for r in records], ddof=1)
    )

    report = {
        "holdout_seeds": list(HOLDOUT_SEEDS),
        "wall_time_sec": elapsed,
        "frozen_config": frozen_cfg.model_dump(mode="json"),
        "paired_summary": paired_report_to_dict(records, summary)["summary"],
        "phase1_on_holdout_summary": paired_report_to_dict(p1_holdout_recs, p1_holdout_sum)[
            "summary"
        ],
        "extra_stats": {
            "sys_sortino": [sys_sortino, sys_sortino_std],
            "sys_calmar": [sys_calmar, sys_calmar_std],
            "suit_sortino": [suit_sortino, suit_sortino_std],
            "eq_bh_ret": [eq_bh_ret, eq_bh_ret_std],
            "eq_bh_sharpe": [eq_bh_sh, eq_bh_sh_std],
            "eq_bh_maxdd": [eq_bh_dd, eq_bh_dd_std],
        },
        "vs_suitability_bh": {
            "jkm": jkm_bh.model_dump(mode="json"),
            "ledoit_wolf_hac": lw_hac_bh.model_dump(mode="json"),
            "ledoit_wolf_boot": lw_boot_bh.model_dump(mode="json"),
            "stationary_bootstrap": sb_bh.model_dump(mode="json"),
        },
        "vs_phase1_system": {
            "jkm": jkm_p1.model_dump(mode="json"),
            "ledoit_wolf_hac": lw_hac_p1.model_dump(mode="json"),
            "ledoit_wolf_boot": lw_boot_p1.model_dump(mode="json"),
            "stationary_bootstrap": sb_p1.model_dump(mode="json"),
            "dsr_active": dsr_vs_p1.model_dump(mode="json"),
        },
        "dsr_system_absolute": dsr_abs.model_dump(mode="json"),
        "per_seed": paired_report_to_dict(records, summary)["per_seed"],
    }
    out_path = diag_dir / "phase7_holdout_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== Phase 7 HELD-OUT Summary (30 Unseen Seeds 1000..1029, {elapsed:.1f}s) ===")
    print(
        f"  System             : Ret={summary.system_return.mean:.2%} +/- "
        f"{summary.system_return.std:.2%} | "
        f"Sharpe={summary.system_sharpe.mean:.3f} +/- {summary.system_sharpe.std:.3f} | "
        f"Sortino={sys_sortino:.3f} +/- {sys_sortino_std:.3f} | "
        f"MaxDD={summary.system_maxdd.mean:.2%} +/- {summary.system_maxdd.std:.2%} | "
        f"Calmar={sys_calmar:.3f} +/- {sys_calmar_std:.3f}"
    )
    print(
        f"  Suitability BH     : Ret={summary.suitability_return.mean:.2%} +/- "
        f"{summary.suitability_return.std:.2%} | "
        f"Sharpe={summary.suitability_sharpe.mean:.3f} +/- {summary.suitability_sharpe.std:.3f} | "
        f"Sortino={suit_sortino:.3f} +/- {suit_sortino_std:.3f} | "
        f"MaxDD={summary.suitability_maxdd.mean:.2%} +/- {summary.suitability_maxdd.std:.2%}"
    )
    print(
        f"  Equal-Weight BH    : Ret={eq_bh_ret:.2%} +/- {eq_bh_ret_std:.2%} | "
        f"Sharpe={eq_bh_sh:.3f} +/- {eq_bh_sh_std:.3f} | "
        f"MaxDD={eq_bh_dd:.2%} +/- {eq_bh_dd_std:.2%}"
    )
    print(
        f"  Paired vs SuitBH   : dRet={summary.delta_return.mean:+.3%} "
        f"(p={summary.delta_return.p_value:.4f}) | "
        f"dSharpe={summary.delta_sharpe.mean:+.4f} (p={summary.delta_sharpe.p_value:.4f}) | "
        f"JKM p={jkm_bh.p_value:.4f} | LW-Boot p={lw_boot_bh.p_value:.4f}"
    )
    print(
        f"  Paired vs Phase 1  : P1_Sh={p1_holdout_sum.system_sharpe.mean:.3f} -> "
        f"Final_Sh={summary.system_sharpe.mean:.3f} | "
        f"JKM dSh={jkm_p1.delta_sharpe_ann:+.4f} (p={jkm_p1.p_value:.4f}) | "
        f"LW-Boot p={lw_boot_p1.p_value:.4f} | "
        f"StatBoot dRet={sb_p1.delta_return_mean:+.3%} "
        f"[{sb_p1.delta_return_ci95[0]:+.3%}, {sb_p1.delta_return_ci95[1]:+.3%}]"
    )
    print(
        f"  Fee / Veto / Inv   : Fee={summary.fee_drag_2yr_pct.mean:.3f}% (2yr) / "
        f"{summary.fee_drag_ann_pct.mean:.3f}%/yr | Veto={summary.veto_rate.mean:.4%} | "
        f"InvZero={summary.all_invariants_zero}"
    )
    print(
        f"  DSR (N={dsr_abs.n_trials})      : Abs_DSR={dsr_abs.dsr:.4f} | "
        f"Active_vs_P1_PSR={dsr_vs_p1.dsr:.4f}"
    )
    print(f"Saved held-out report to {out_path}")


if __name__ == "__main__":
    main()
