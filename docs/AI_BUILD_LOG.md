# AI Assistance & Build Audit Log

## Tools & Engines Utilized
- **Claude (Anthropic):** Initial architecture planning, multi-round trap-finding and plan audit, and post-build code/doc review.
- **Gemini / Antigravity Coding Agent:** Implementation, LangGraph pipeline & compliance engine build, test suite construction, Docker packaging, and empirical debugging.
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
