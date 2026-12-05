# AI Assistance & Build Audit Log

## Tools & Engines Utilized
- **Claude (Anthropic):** Initial architecture planning, multi-round trap-finding and plan audit, and post-build code/doc review.
- **Gemini / Antigravity Coding Agent:** Implementation, deterministic finite-state pipeline & compliance engine build, paired CRN harness, stateful Hypothesis & AST mutation verification, Docker digest pinning, and empirical debugging.
- **Static & Reproducibility Tooling:** `uv` (`uv.lock`), `ruff` (lint + format), `mypy --strict`, `pytest`.

## Entry 001 — Architectural Plan Audit
- **Context:** Audited initial project plan against Yubi Campus Challenge mandates.
- **Decision:** Replaced per-tick LLM compliance gating and mocked demo mode with a deterministic multi-agent hot loop, passive tick-level drift pre-enrichment, atomic batch validation, and `--market-data`/`--clients`/`--rules`/`--assets` overrides.

## Entry 002 — Bug Diagnosis: Asymmetric Deadband, Unscaled Sells & T0 Cash Double-Count
- **What Happened:** Initial full-horizon run (`test-seq`) achieved `0` breaches, but showed an alarming **15.12% compliance veto rate (`4,488 / 29,688` proposals)** and **1.679% fee drag** (`Ret=5.82%` vs `6.27%` baseline).
- **Root-Cause Diagnosis:** Querying `outputs/test-seq.db` grouped by `rules_triggered_json` revealed 3,549 `R10_DAILY_TURNOVER_CAP` blocks and 676 `R05_MIN_LIQUID_RESERVE_PCT` blocks:
  1. `optimizer.py` scaled discretionary `buy_deltas` under the 15% daily turnover cap while leaving `sell_deltas` unscaled, causing unscaled sells to repeatedly trip `R10`.
  2. Applying an independent 1.5% deadband skipped some sells while executing buys in the same risk class (`R04` blocks).
  3. `non_t0_buy_headroom` added `used_sell_turn` even when the sell was a `T0` T-bill (`SHV`/`SGOV`), double-counting `T0` proceeds that were already inside `liquid_reserve_pct` (causing the remaining 65 `R05` blocks).
- **Fix & Verification:** Scaled sells and buys jointly within `0.90 * max_daily_turnover_pct`, increased discretionary rebalance deadband to `3.5%` with `15d/60d` momentum smoothing, excluded `tbill_cash` sells from `non_t0_buy_headroom`, and routed excess operational cash into `T0` T-bills. Re-running dropped veto rate from **15.12% → 0.00%** across all 5 benchmark seeds and cut 2-year fee drag from **1.68% → 0.60%**.

## Entry 003 — Checkpoint Recovery Interval Consistency
- **Context:** When checkpointing every `N=25` ticks, a crash between checkpoints leaves `idempotency_keys` and `audit_events` for `tick > last_completed_tick` in SQLite while `states` rolls back to `last_completed_tick`.
- **Fix:** Updated `PortfolioLedger.load_checkpoint()` to keep keys `<= last_completed_tick` (blocking double-fills) while atomically deleting uncommitted `tick > last_completed_tick` rows before replay, verified via bit-for-bit parity in `test_parallel_workers_parity_and_checkpoint_resume`.

## Entry 004 — Pandas `pct_change` Halt-Gap Warning & Test Audit Assertion
- **Context:** `pytest` surfaced 426 `FutureWarning`s from `pct_change()` default padding (which also turns halted `NaN` prices into fake `0%` returns) and caught an extra ledger defense-in-depth `FAIL_CLOSED_BLOCK` audit row when a passive-drift client emitted `HOLD` during a fault-injected compliance tick.
- **Fix:** Switched to `pct_change(fill_method=None)` and updated invariant assertion to verify all 10 injected clients logged `FAIL_CLOSED_BLOCK` with zero `EXECUTED` rows on tick 50.

## Entry 005 — Phase 1–3 Quantitative Overhaul & Acceptance Gate (`30` Dev Seeds `1..30`)
- **Hypothesis & Diagnostic (`phase1_diagnose.py`):** In a Student-t ($\nu=5$) GARCH(1,1) market with i.i.d. drifts, directional momentum has zero true predictability. Paired 30-seed testing confirmed all 12 cross-sectional and all 10 per-asset momentum ICs straddle zero (`XS 1d Spearman=+0.0010, p=0.764`), costing `-7.7 bps` Sharpe (`p=0.0023`) from `0.289%/yr` fee drag, while EWMA vol predicted 5d realized vol (`+0.343, p=7.97e-22`).
- **Root-Cause Audit (`attr1.db`) & Phase 2 Cost Reduction:** Inspecting `attr1.db` showed 96.06% of fees came from discretionary rebalancing churn and 3,948 micro-trades in `SGOV`. Naive wide deadbands initially trapped `ultra_conservative` accounts in `11.8%` uninvested cash (`0%` yield). Adding `sweep_excess_cash_to_tbill`, restricting discretionary `T0` sells to on-demand buy funding, `6%` spread-scaled deadbands, `0.75%` post-scaling minimum trade size, `25%` edge rebalancing, and batch netting (`p2_sweep_band6_edge25_net`) cut fee drag by `88.6%` (`0.289%/yr -> 0.033%/yr`) and recovered `+0.076` Sharpe vs Phase 1 (`p=0.0126`).
- **Phase 3 Acceptance Gate:** Removing momentum (`global_inv_vol`) cut fee drag further to `0.018%/yr` and improved dev Sharpe to `0.412` (`vs P1 +0.082, p=0.021`). Portfolio-level vol-targeting (`target_vol_mult`) and `class_inv_vol` degraded aggregate/stress Sharpe and were rejected per the gate.

## Entry 006 — Phase 5–6 Verification, Dependency Pruning & Stale DB Reset Fix
- **Stateful & Mutation Verification:** Added a `Hypothesis` `RuleBasedStateMachine` vs an independent `Decimal` reference model (`80` runs × `35` steps), `workers=4` parity + SIGKILL crash-resume tests, contradictory-profile tests, and an AST mutation harness achieving `257/257 (100.00%)` killed across `src/compliance/engine.py` (`210/210`) and `src/ledger/store.py` (`47/47`).
- **LangGraph Removal & Reproducibility:** Replaced `StateGraph` with `_execute_state_machine` in `src/agents/pipeline.py`, pruning 32 dependencies down to 11 runtime packages (`0` vulns in `pip-audit-report.json`), committing `sbom.cdx.json`, digest-pinning `Dockerfile`, and proving identical `--no-cache` image digests under `SOURCE_DATE_EPOCH=1735689600`.
- **Benchmark Bug Caught in `src/sim/runner.py`:** Running sequential benchmarks revealed stale `{run_id}.db` / `-wal` / `-shm` / `_audit.jsonl` files from earlier `resume=False` runs poisoned subsequent fresh runs with `DUPLICATE_SKIPPED` events. Added explicit artifact cleanup on `resume=False` (plus regression test) before running Phase 7 held-out seeds (`1000..1029`).
