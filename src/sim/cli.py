"""Command-line entrypoint for executing the end-to-end portfolio management simulation."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import cast

from agents.llm_adapter import LLMMode
from assets.loader import load_asset_universe
from clients.loader import load_clients
from clients.models import ZERO
from compliance.loader import load_rules
from market.clock import SimulationClock
from market.loader import load_market_data
from sim.runner import run_simulation


def _default_data_dir() -> Path:
    env_dir = os.environ.get("YUBI_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    # Works both from repo checkout and editable/container installs
    repo_candidate = Path(__file__).resolve().parent.parent.parent / "data"
    if repo_candidate.exists():
        return repo_candidate
    return Path.cwd() / "data"


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with env-var fallbacks for container/evaluator overrides."""
    data_dir = _default_data_dir()
    parser = argparse.ArgumentParser(
        prog="yubi-pms",
        description="Deterministic Multi-Agent Autonomous Portfolio Management System (Problem 5).",
    )
    parser.add_argument(
        "--market-data",
        type=Path,
        default=Path(os.environ.get("YUBI_MARKET_DATA", str(data_dir / "sample_market.csv"))),
        help="Path to multi-asset market price CSV (wide or tidy schema).",
    )
    parser.add_argument(
        "--clients",
        type=Path,
        default=Path(os.environ.get("YUBI_CLIENTS", str(data_dir / "sample_clients.json"))),
        help="Path to client suitability profiles JSON/YAML.",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=Path(os.environ.get("YUBI_RULES", str(data_dir / "sample_rules.yaml"))),
        help="Path to declarative suitability rules YAML/JSON.",
    )
    parser.add_argument(
        "--assets",
        type=Path,
        default=Path(os.environ.get("YUBI_ASSETS", str(data_dir / "sample_assets.yaml"))),
        help="Path to asset universe metadata YAML/JSON.",
    )
    parser.add_argument(
        "--llm-mode",
        choices=("off", "ollama", "api"),
        default=os.environ.get("YUBI_LLM_MODE", "off"),
        help="Optional decoupled LLM adapter mode (default: off).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("YUBI_WORKERS", "4")),
        help="Number of warm ProcessPoolExecutor workers (>1 enables tick-barrier parallelism).",
    )
    parser.add_argument(
        "--warmup-ticks",
        type=int,
        default=None,
        help=(
            "Leading market rows reserved for warm-up lookback (default: 60 if rows > 504 else 0)."
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="Persist atomic simulation checkpoint every N ticks.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="yubi-sim",
        help="Deterministic run identifier for audit DB and idempotency keys.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("YUBI_OUTPUT_DIR", "outputs")),
        help="Directory for SQLite audit DB, JSONL log, checkpoints, and summary.json.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from the last SQLite checkpoint for --run-id.",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="Optional cap on active ticks to execute.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute end-to-end simulation, verify all system invariants, and gate exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    assets = load_asset_universe(args.assets)
    rules = load_rules(args.rules)
    clients = load_clients(args.clients)
    market_data = load_market_data(args.market_data, assets=assets)

    warmup = (
        args.warmup_ticks
        if args.warmup_ticks is not None
        else (60 if market_data.total_rows > 504 else min(20, max(0, market_data.total_rows // 10)))
    )
    clock = SimulationClock(market_data, warmup_ticks=warmup)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = run_simulation(
        clock=clock,
        clients=clients,
        assets=assets,
        rules=rules,
        run_id=args.run_id,
        workers=max(1, args.workers),
        checkpoint_every=args.checkpoint_every,
        output_dir=args.output_dir,
        resume=args.resume,
        max_ticks=args.max_ticks,
        llm_mode=cast(LLMMode, args.llm_mode),
    )

    s = result.summary
    summary_path = args.output_dir / f"{result.run_id}_summary.json"
    summary_path.write_text(s.model_dump_json(indent=2), encoding="utf-8")

    invariants_passed = (
        s.active_breach_count == 0
        and s.unresolved_breach_count == 0
        and s.double_fill_count == 0
        and s.max_conservation_error == ZERO
    )

    print("=== Yubi Autonomous Portfolio Management System (Problem 5) ===")
    print(f"Run ID          : {result.run_id}")
    print(f"Clients / Ticks : {s.total_clients} accounts x {s.total_ticks} ticks")
    print(
        f"Wall Time       : {s.wall_time_sec:.2f}s "
        f"({s.throughput_client_ticks_per_sec:.1f} client-ticks/s)"
    )
    print(
        f"Latency (ms)    : p50={s.latency_p50_ms:.3f} | "
        f"p95={s.latency_p95_ms:.3f} | p99={s.latency_p99_ms:.3f}"
    )
    print(
        f"System Perf     : Ret={s.system_stats.annualized_return:.2%} | "
        f"Sharpe={s.system_stats.sharpe_ratio:.3f} | Sortino={s.system_stats.sortino_ratio:.3f} | "
        f"MaxDD={s.system_stats.max_drawdown:.2%} | Calmar={s.system_stats.calmar_ratio:.3f}"
    )
    print(
        f"Suitability BH  : Ret={s.suitability_baseline.annualized_return:.2%} | "
        f"Sharpe={s.suitability_baseline.sharpe_ratio:.3f} | "
        f"MaxDD={s.suitability_baseline.max_drawdown:.2%}"
    )
    print(
        f"EqualWeight BH  : Ret={s.equal_weight_baseline.annualized_return:.2%} | "
        f"Sharpe={s.equal_weight_baseline.sharpe_ratio:.3f} | "
        f"MaxDD={s.equal_weight_baseline.max_drawdown:.2%}"
    )
    print(
        f"Compliance/Cost : VetoRate={s.compliance_veto_rate:.2%} "
        f"({s.blocked_proposals}/{s.total_proposals}) | "
        f"Remediations={s.remediation_events} | FeeDrag={s.turnover_fee_drag_pct:.3f}%"
    )
    print(
        f"Invariants      : ActiveBreaches={s.active_breach_count} | "
        f"UnresolvedDrift={s.unresolved_breach_count} | DoubleFills={s.double_fill_count} | "
        f"MaxConservationErr={s.max_conservation_error} | PASS={invariants_passed}"
    )
    print(f"Proj Residual   : MaxProjectionResidual={s.max_projection_residual:.6g}")
    print(f"Audit Summary   : {result.llm_summary}")
    print(f"Artifacts       : {summary_path} | {result.db_path}")

    return 0 if invariants_passed else 1


if __name__ == "__main__":
    sys.exit(main())
