"""Phase 2 Experiment: Cost Reduction Alone (Bands, Min Trade Size, Batch Netting) on Dev 1..30."""

from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from agents.optimizer import OptimizerConfig
from assets.loader import load_asset_universe
from clients.loader import load_clients
from compliance.loader import load_rules
from sim.evaluation import (
    DEV_SEEDS,
    PairedSuiteSummary,
    SeedEvaluationRecord,
    paired_report_to_dict,
    run_paired_seed_suite,
    summarize_sample,
)


def _record_trial(
    log_path: Path,
    trial_name: str,
    phase: str,
    config: OptimizerConfig,
    summary: PairedSuiteSummary,
    records: list[SeedEvaluationRecord],
    baseline_records: list[SeedEvaluationRecord] | None,
) -> dict[str, Any]:
    """Append trial outcome to persistent trial_log.json for Phase 4 DSR accounting."""
    existing: list[dict[str, Any]] = []
    if log_path.exists():
        loaded = json.loads(log_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            existing = [entry for entry in loaded if entry.get("trial_name") != trial_name]

    vs_base_dsharpe: float | None = None
    vs_base_p: float | None = None
    if baseline_records is not None:
        diffs = [
            r.system_stats.sharpe_ratio - b.system_stats.sharpe_ratio
            for r, b in zip(records, baseline_records, strict=True)
        ]
        comp = summarize_sample(diffs)
        vs_base_dsharpe = comp.mean
        vs_base_p = comp.p_value

    entry: dict[str, Any] = {
        "trial_name": trial_name,
        "phase": phase,
        "seeds": list(summary.seeds),
        "config": config.model_dump(mode="json"),
        "system_return_mean": summary.system_return.mean,
        "suitability_return_mean": summary.suitability_return.mean,
        "delta_return_mean": summary.delta_return.mean,
        "delta_return_p": summary.delta_return.p_value,
        "system_sharpe_mean": summary.system_sharpe.mean,
        "suitability_sharpe_mean": summary.suitability_sharpe.mean,
        "delta_sharpe_mean": summary.delta_sharpe.mean,
        "delta_sharpe_ci95": [summary.delta_sharpe.ci_95_low, summary.delta_sharpe.ci_95_high],
        "delta_sharpe_p": summary.delta_sharpe.p_value,
        "delta_agg_sharpe_mean": summary.delta_agg_sharpe.mean,
        "delta_agg_sharpe_p": summary.delta_agg_sharpe.p_value,
        "delta_maxdd_mean": summary.delta_maxdd.mean,
        "fee_drag_2yr_pct": summary.fee_drag_2yr_pct.mean,
        "fee_drag_ann_pct": summary.fee_drag_ann_pct.mean,
        "veto_rate": summary.veto_rate.mean,
        "remediation_events_mean": summary.remediation_events.mean,
        "all_invariants_zero": summary.all_invariants_zero,
        "vs_phase1_delta_sharpe": vs_base_dsharpe,
        "vs_phase1_p": vs_base_p,
        "agg_system_sharpes": [r.agg_system_stats.sharpe_ratio for r in records],
    }
    existing.append(entry)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return entry


def main() -> None:
    """Evaluate Phase 2 cost-reduction candidates on DEV_SEEDS (1..30)."""
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    diag_dir = root / "outputs" / "diagnostics"
    exp_dir = root / "outputs" / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = exp_dir / "trial_log.json"

    assets = load_asset_universe(data_dir / "sample_assets.yaml")
    rules = load_rules(data_dir / "sample_rules.yaml")
    clients = load_clients(data_dir / "sample_clients.json")

    baseline_path = diag_dir / "phase1_paired_baseline.json"
    baseline_records: list[SeedEvaluationRecord] | None = None
    if baseline_path.exists():
        raw_base = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_records = [SeedEvaluationRecord.model_validate(r) for r in raw_base["per_seed"]]
        base_summary = PairedSuiteSummary.model_validate(raw_base["summary"])
        _record_trial(
            log_path,
            "p1_baseline",
            "phase1",
            OptimizerConfig(
                deadband_pct=Decimal("0.035"),
                rel_band_pct=Decimal("0"),
                cash_sweep_band_pct=None,
                min_trade_nav_pct=Decimal("0"),
                spread_band_multiplier=Decimal("0"),
                rebalance_to_edge_frac=Decimal("0"),
                enable_batch_netting=False,
                sweep_excess_cash_to_tbill=False,
            ),
            base_summary,
            baseline_records,
            None,
        )

    candidates: list[tuple[str, OptimizerConfig]] = [
        (
            "p2_sweep_band6_min075_net",
            OptimizerConfig(
                deadband_pct=Decimal("0.060"),
                rel_band_pct=Decimal("0.00"),
                cash_sweep_band_pct=Decimal("0.020"),
                min_trade_nav_pct=Decimal("0.0075"),
                spread_band_multiplier=Decimal("100"),
                rebalance_to_edge_frac=Decimal("0.00"),
                enable_batch_netting=True,
                sweep_excess_cash_to_tbill=True,
            ),
        ),
        (
            "p2_sweep_band6_edge25_net",
            OptimizerConfig(
                deadband_pct=Decimal("0.060"),
                rel_band_pct=Decimal("0.00"),
                cash_sweep_band_pct=Decimal("0.020"),
                min_trade_nav_pct=Decimal("0.0075"),
                spread_band_multiplier=Decimal("100"),
                rebalance_to_edge_frac=Decimal("0.25"),
                enable_batch_netting=True,
                sweep_excess_cash_to_tbill=True,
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
        entry = _record_trial(log_path, name, "phase2", cfg, summary, records, baseline_records)

        out_path = exp_dir / f"{name}.json"
        out_path.write_text(
            json.dumps(paired_report_to_dict(records, summary), indent=2),
            encoding="utf-8",
        )
        vs_p1 = (
            f"{entry['vs_phase1_delta_sharpe']:+.4f} (p={entry['vs_phase1_p']:.4f})"
            if entry["vs_phase1_delta_sharpe"] is not None
            else "n/a"
        )
        print(
            f"[{name}] {elapsed:.1f}s | InvZero={summary.all_invariants_zero} | "
            f"Fee={summary.fee_drag_ann_pct.mean:.3f}%/yr | "
            f"SysRet={summary.system_return.mean:.2%} | "
            f"dRet={summary.delta_return.mean:+.3%} | "
            f"dSharpe={summary.delta_sharpe.mean:+.4f} (p={summary.delta_sharpe.p_value:.4f}) | "
            f"vs P1={vs_p1} | Veto={summary.veto_rate.mean:.4%}"
        )


if __name__ == "__main__":
    main()
