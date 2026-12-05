"""Phase 3 Experiment: Inverse-Vol & Portfolio Vol Targeting on Dev Seeds (1..30)."""

from __future__ import annotations

import json
import sys
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase2_cost_reduction import _record_trial  # noqa: E402

from agents.optimizer import OptimizerConfig  # noqa: E402
from assets.loader import load_asset_universe  # noqa: E402
from clients.loader import load_clients  # noqa: E402
from compliance.loader import load_rules  # noqa: E402
from sim.evaluation import (  # noqa: E402
    DEV_SEEDS,
    PairedSuiteSummary,
    SeedEvaluationRecord,
    paired_report_to_dict,
    run_paired_seed_suite,
    summarize_sample,
)


def main() -> None:
    """Evaluate Phase 3 inverse-vol and portfolio vol-targeting candidates on DEV_SEEDS (1..30)."""
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    exp_dir = root / "outputs" / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = exp_dir / "trial_log.json"

    assets = load_asset_universe(data_dir / "sample_assets.yaml")
    rules = load_rules(data_dir / "sample_rules.yaml")
    clients = load_clients(data_dir / "sample_clients.json")

    p1_path = root / "outputs" / "diagnostics" / "phase1_paired_baseline.json"
    p1_records: list[SeedEvaluationRecord] | None = None
    if p1_path.exists():
        raw_p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        p1_records = [SeedEvaluationRecord.model_validate(r) for r in raw_p1["per_seed"]]

    p2_path = exp_dir / "p2_sweep_band6_edge25_net.json"
    p2_records: list[SeedEvaluationRecord] | None = None
    if p2_path.exists():
        raw_p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        p2_records = [SeedEvaluationRecord.model_validate(r) for r in raw_p2["per_seed"]]

    candidates: list[tuple[str, OptimizerConfig]] = [
        (
            "p3_global_invvol_vt085_rel",
            OptimizerConfig(
                deadband_pct=Decimal("0.025"),
                rel_band_pct=Decimal("0.35"),
                strategy_mode="global_inv_vol",
                target_vol_mult=0.85,
            ),
        ),
        (
            "p3_class_invvol_vt085_rel",
            OptimizerConfig(
                deadband_pct=Decimal("0.025"),
                rel_band_pct=Decimal("0.35"),
                strategy_mode="class_inv_vol",
                target_vol_mult=0.85,
            ),
        ),
    ]

    for name, cfg in candidates:
        t0 = time.perf_counter()
        print(f"\nRunning {name} across {len(DEV_SEEDS)} dev seeds...")
        records, summary = run_paired_seed_suite(
            assets=assets,
            clients=clients,
            rules=rules,
            seeds=DEV_SEEDS,
            regime="normal",
            max_workers=12,
            optimizer_config=cfg,
        )
        elapsed = time.perf_counter() - t0
        _record_trial(log_path, name, "phase3", cfg, summary, records, p1_records)

        out_path = exp_dir / f"{name}.json"
        out_path.write_text(
            json.dumps(paired_report_to_dict(records, summary), indent=2),
            encoding="utf-8",
        )

        vs_p2_str = "n/a"
        if p2_records is not None:
            diffs_p2 = [
                r.system_stats.sharpe_ratio - b.system_stats.sharpe_ratio
                for r, b in zip(records, p2_records, strict=True)
            ]
            c2 = summarize_sample(diffs_p2)
            vs_p2_str = f"{c2.mean:+.4f} (p={c2.p_value:.4f})"

        print(
            f"[{name}] {elapsed:.1f}s | InvZero={summary.all_invariants_zero} | "
            f"Fee={summary.fee_drag_ann_pct.mean:.3f}%/yr | "
            f"SysRet={summary.system_return.mean:.2%} | "
            f"dRet={summary.delta_return.mean:+.3%} (p={summary.delta_return.p_value:.4f}) | "
            f"dSharpe={summary.delta_sharpe.mean:+.4f} (p={summary.delta_sharpe.p_value:.4f}) | "
            f"dAggSh={summary.delta_agg_sharpe.mean:+.4f} "
            f"(p={summary.delta_agg_sharpe.p_value:.4f}) | "
            f"vs P2={vs_p2_str} | Veto={summary.veto_rate.mean:.4%}"
        )


if __name__ == "__main__":
    _ = PairedSuiteSummary
    main()
