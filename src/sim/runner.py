"""Multi-client tick-barrier simulation coordinator with warm ProcessPoolExecutor."""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from agents.llm_adapter import LLMMode, summarize_audit_events
from agents.optimizer import OptimizerConfig
from agents.pipeline import run_client_tick_pipeline
from agents.research import MarketSignals, compute_market_signals
from assets.models import AssetUniverse
from clients.models import ZERO, AccountState, ClientProfile
from compliance.engine import detect_drift
from compliance.models import RuleSet
from compliance.schemas import DriftReport, ProposedBatch
from ledger.models import AuditRecord
from ledger.store import PortfolioLedger, init_account_state
from market.clock import SimulationClock
from sim.metrics import BenchmarkSummary, compute_baselines, compute_nav_stats

# Worker-local state initialized once per warm ProcessPoolExecutor process
_W_ASSETS: AssetUniverse | None = None
_W_RULES: RuleSet | None = None
_W_MAX_RETRIES: int = 2
_W_OPT_CONFIG: OptimizerConfig | None = None


def _init_worker(
    assets: AssetUniverse,
    rules: RuleSet,
    max_retries: int,
    optimizer_config: OptimizerConfig,
) -> None:
    global _W_ASSETS, _W_RULES, _W_MAX_RETRIES, _W_OPT_CONFIG
    _W_ASSETS = assets
    _W_RULES = rules
    _W_MAX_RETRIES = max_retries
    _W_OPT_CONFIG = optimizer_config


def _worker_process_client(
    task: tuple[
        ClientProfile,
        AccountState,
        dict[str, Decimal | None],
        MarketSignals,
        int,
        str,
        str,
        bool,
    ],
) -> tuple[str, ProposedBatch, list[AuditRecord], str | None, DriftReport, float]:
    assert _W_ASSETS is not None and _W_RULES is not None
    client, acct_state, prices, signals, tick, date_str, run_id, sim_err = task
    t0 = time.perf_counter_ns()
    batch, recs, outcome_ov, pre_drift = run_client_tick_pipeline(
        client=client,
        account_state=acct_state,
        market_prices=prices,
        signals=signals,
        assets=_W_ASSETS,
        rules=_W_RULES,
        tick=tick,
        date_str=date_str,
        run_id=run_id,
        max_retries=_W_MAX_RETRIES,
        simulate_compliance_error=sim_err,
        optimizer_config=_W_OPT_CONFIG,
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    return (client.client_id, batch, recs, outcome_ov, pre_drift, elapsed_ms)


class SimulationResult:
    """Complete output of a simulation run including benchmark summary and final states."""

    def __init__(
        self,
        run_id: str,
        summary: BenchmarkSummary,
        final_states: dict[str, AccountState],
        nav_history: dict[str, list[str]],
        llm_summary: str,
        db_path: Path | None,
        jsonl_path: Path | None,
    ) -> None:
        self.run_id = run_id
        self.summary = summary
        self.final_states = final_states
        self.nav_history = nav_history
        self.llm_summary = llm_summary
        self.db_path = db_path
        self.jsonl_path = jsonl_path


def run_simulation(
    clock: SimulationClock,
    clients: tuple[ClientProfile, ...],
    assets: AssetUniverse,
    rules: RuleSet,
    run_id: str | None = None,
    workers: int = 1,
    max_retries: int = 2,
    checkpoint_every: int = 25,
    output_dir: Path | None = None,
    resume: bool = False,
    max_ticks: int | None = None,
    llm_mode: LLMMode = "off",
    simulate_compliance_error_tick: int | None = None,
    optimizer_config: OptimizerConfig | None = None,
) -> SimulationResult:
    """Run full multi-agent simulation with tick-barrier synchronization and invariant checks."""
    opt_cfg = optimizer_config or OptimizerConfig()
    effective_run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    db_path = (output_dir / f"{effective_run_id}.db") if output_dir else None
    jsonl_path = (output_dir / f"{effective_run_id}_audit.jsonl") if output_dir else None
    if not resume:
        for stale in (
            db_path,
            Path(f"{db_path}-wal") if db_path is not None else None,
            Path(f"{db_path}-shm") if db_path is not None else None,
            jsonl_path,
        ):
            if stale is not None and stale.exists():
                stale.unlink()

    tick0_prices = clock.current_prices(0)
    client_map = {c.client_id: c for c in clients}
    init_states = {c.client_id: init_account_state(c, tick0_prices) for c in clients}

    ledger = PortfolioLedger(
        run_id=effective_run_id,
        clients=client_map,
        initial_states=init_states,
        assets=assets,
        rules=rules,
        db_path=db_path,
        jsonl_path=jsonl_path,
    )

    start_tick = 0
    nav_history: dict[str, list[str]] = {c.client_id: [] for c in clients}
    if resume:
        ckpt = ledger.load_checkpoint()
        if ckpt is not None:
            last_done, loaded_navs = ckpt
            start_tick = last_done + 1
            nav_history = loaded_navs

    total_target_ticks = (
        min(clock.num_ticks, max_ticks) if max_ticks is not None else clock.num_ticks
    )

    latencies_ms: list[float] = []
    active_breach_count = 0
    unresolved_breach_count = 0
    double_fill_count = 0
    max_conservation_error = ZERO
    max_projection_residual = 0.0
    total_proposals = 0
    blocked_proposals = 0
    remediation_events = 0
    fail_closed_events = 0

    wall_start = time.perf_counter()
    pool: ProcessPoolExecutor | None = None
    try:
        if workers > 1:
            pool = ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(assets, rules, max_retries, opt_cfg),
            )

        for tick in range(start_tick, total_target_ticks):
            date_str = clock.date_for_tick(tick)
            market_prices = clock.current_prices(tick)
            visible_df = clock.visible_history(tick, max_window=120)

            # 1. Advance T+N settlements before trading tick
            ledger.advance_settlements(tick, market_prices)

            # 2. Research Agent runs once per tick (strictly <= tick history)
            signals = compute_market_signals(tick, date_str, visible_df, assets)
            inject_err = (
                simulate_compliance_error_tick is not None
                and tick == simulate_compliance_error_tick
            )

            # 3. Evaluate all 50 clients (warm ProcessPoolExecutor or deterministic sequential)
            worker_outputs: list[
                tuple[str, ProposedBatch, list[AuditRecord], str | None, DriftReport, float]
            ] = []

            if pool is not None:
                tasks = [
                    (
                        client_map[c.client_id],
                        ledger.states[c.client_id],
                        market_prices,
                        signals,
                        tick,
                        date_str,
                        effective_run_id,
                        inject_err,
                    )
                    for c in clients
                ]
                chunk = max(1, len(clients) // max(1, workers))
                worker_outputs = list(pool.map(_worker_process_client, tasks, chunksize=chunk))
            else:
                for c in clients:
                    t0 = time.perf_counter_ns()
                    batch, recs, ov, pre_drift = run_client_tick_pipeline(
                        client=c,
                        account_state=ledger.states[c.client_id],
                        market_prices=market_prices,
                        signals=signals,
                        assets=assets,
                        rules=rules,
                        tick=tick,
                        date_str=date_str,
                        run_id=effective_run_id,
                        max_retries=max_retries,
                        simulate_compliance_error=inject_err,
                        optimizer_config=opt_cfg,
                    )
                    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                    worker_outputs.append((c.client_id, batch, recs, ov, pre_drift, elapsed_ms))

            # 4. Tick-barrier coordinator commits & post-tick invariant audit
            for cid, batch, recs, ov, pre_drift, elapsed_ms in worker_outputs:
                latencies_ms.append(elapsed_ms)
                total_proposals += 1 + sum(1 for r in recs if r.compliance_verdict == "BLOCK")
                blocked_proposals += sum(1 for r in recs if r.compliance_verdict == "BLOCK")
                fail_closed_events += sum(1 for r in recs if r.final_outcome == "FAIL_CLOSED_BLOCK")
                if batch.is_remediation and batch.orders:
                    remediation_events += 1

                updated_state, _, _ = ledger.execute_batch(
                    batch=batch,
                    date_str=date_str,
                    market_prices=market_prices,
                    prior_audit_records=recs,
                    final_outcome_override=ov,
                )

                # Verify end-of-tick ledger conservation
                err = abs(updated_state.conservation_discrepancy(market_prices))
                if err > max_conservation_error:
                    max_conservation_error = err
                if batch.projection_residual > max_projection_residual:
                    max_projection_residual = batch.projection_residual

                # Verify end-of-tick suitability compliance invariant (skip intentional fault tick)
                if not inject_err:
                    post_drift = detect_drift(
                        client_map[cid], updated_state, market_prices, assets, rules
                    )
                    if post_drift.has_remediable_breach:
                        unresolved_breach_count += 1
                    if pre_drift.is_compliant and not post_drift.is_compliant and batch.orders:
                        active_breach_count += 1

                nav_val = updated_state.nav(market_prices)
                nav_history[cid].append(f"{nav_val:.2f}")

            if checkpoint_every > 0 and (
                (tick + 1) % checkpoint_every == 0 or tick == total_target_ticks - 1
            ):
                ledger.save_checkpoint(tick, nav_history)

        wall_elapsed = max(1e-6, time.perf_counter() - wall_start)
        audit_recs = ledger.audit_records
        double_fill_count = sum(1 for r in audit_recs if r.final_outcome == "DUPLICATE_SKIPPED")

        # Compute financial stats + baselines
        nav_float_lists = [
            [float(x) for x in nav_history[c.client_id]]
            for c in clients
            if nav_history[c.client_id]
        ]
        sys_stats = compute_nav_stats(nav_float_lists)
        eq_base, suit_base = compute_baselines(clock, clients, assets, rules)

        total_init_cap = sum((s.initial_capital for s in init_states.values()), ZERO)
        total_fees = sum((s.cumulative_tx_costs for s in ledger.states.values()), ZERO)
        fee_drag_pct = (
            float((total_fees / total_init_cap) * Decimal("100")) if total_init_cap > ZERO else 0.0
        )

        lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
        processed_client_ticks = len(clients) * max(0, total_target_ticks - start_tick)
        veto_rate = (blocked_proposals / total_proposals) if total_proposals > 0 else 0.0

        summary = BenchmarkSummary(
            system_stats=sys_stats,
            equal_weight_baseline=eq_base,
            suitability_baseline=suit_base,
            total_clients=len(clients),
            total_ticks=total_target_ticks,
            wall_time_sec=wall_elapsed,
            throughput_client_ticks_per_sec=processed_client_ticks / wall_elapsed,
            latency_p50_ms=float(np.percentile(lat_arr, 50)),
            latency_p95_ms=float(np.percentile(lat_arr, 95)),
            latency_p99_ms=float(np.percentile(lat_arr, 99)),
            total_proposals=total_proposals,
            blocked_proposals=blocked_proposals,
            compliance_veto_rate=veto_rate,
            remediation_events=remediation_events,
            turnover_fee_drag_pct=fee_drag_pct,
            active_breach_count=active_breach_count,
            unresolved_breach_count=unresolved_breach_count,
            double_fill_count=double_fill_count,
            max_conservation_error=max_conservation_error,
            fail_closed_events=fail_closed_events,
            max_projection_residual=max_projection_residual,
        )

        llm_summary = summarize_audit_events(audit_recs, llm_mode=llm_mode)
        final_states: dict[str, AccountState] = dict(ledger.states)

        return SimulationResult(
            run_id=effective_run_id,
            summary=summary,
            final_states=final_states,
            nav_history=nav_history,
            llm_summary=llm_summary,
            db_path=db_path,
            jsonl_path=jsonl_path,
        )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        ledger.close()


def extract_cli_defaults_note() -> dict[str, Any]:
    """Return environment variable names recognized by the CLI."""
    return {
        "YUBI_MARKET_DATA": "Override path for market CSV",
        "YUBI_CLIENTS": "Override path for client profiles JSON/YAML",
        "YUBI_RULES": "Override path for declarative suitability rules YAML/JSON",
        "YUBI_ASSETS": "Override path for asset universe metadata YAML/JSON",
        "YUBI_LLM_MODE": "Optional LLM mode (off|ollama|api), defaults to off",
        "YUBI_WORKERS": "Parallel worker process count",
        "YUBI_OUTPUT_DIR": "Directory for SQLite audit DB, checkpoints, and summary JSON",
    }
