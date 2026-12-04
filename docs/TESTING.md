# Testing & Invariant Verification Report

## Automated Test Suite (`uv run pytest -v`)
**Result:** `27 passed in 123.33s` (0 failed, 0 warnings), verified after final code edit, alongside `ruff format --check`, `ruff check`, and `mypy --strict` (`Success: no issues found in 38 source files`).

### 1. Unit Tests (`tests/unit/`) — 20 tests
- `test_atomic_batch_blocks_joint_cash_overdraw`: Proves two buys (`$6k + $6k`) individually valid against `$8k` cash are rejected jointly (`R01_NO_NEGATIVE_CASH`).
- `test_passive_drift_flags_and_blocks_hold`: Proves equity rally pushing weight to `>55%` with zero trades triggers `detect_drift` and blocks `HOLD` (`R_DRIFT_UNREMEDIATED`).
- `test_breach_reducing_sell_is_allowed` & `test_breach_reducing_sell_cannot_open_new_violation`: Proves de-risking sells (`35% -> 30%` vs `28%` cap) are allowed while pairing them with an ineligible buy is still blocked.
- `test_tier1_remediation_supersedes_tier2_turnover_cap`: Proves Tier 1 remediation (>15% turnover) overrides Tier 2 `R10` cap, while >15% discretionary churn is blocked.
- `test_fail_closed_on_compliance_exception`: Proves unexpected exception inside `ComplianceGate` emits zero trades and `FAIL_CLOSED_BLOCK`.
- `test_halted_ticker_blocks_trades`: Proves `None`/halted price fails `R03_ZERO_PRICE_HALT_GUARD`.
- `test_compliance_evaluation_set` (12 parametrized cases): `12/12` pass (`0` wrongly-allowed, `0` wrongly-blocked).
- `test_ledger_conservation_and_idempotency`: Proves `NAV conservation == 0.00` across `T+1` settlement cycle and duplicate idempotency key rejection.

### 2. Invariant Suite (`tests/invariant/`) — 2 tests
- `test_two_year_fifty_client_zero_breaches_and_conservation`: Full `50` clients × `504` ticks (`25,200` client-ticks) completes with `0` active breaches, `0` unresolved drift breaches, `0` double-fills, and `max_conservation_error == 0`.
- `test_mid_run_compliance_exception_executes_zero_trades`: Fault injection at tick 50 halts all 10 client executions cleanly with zero `EXECUTED` records.

### 3. Adversarial & Override Suite (`tests/adversarial/`) — 5 tests
- `test_adversarial_crash_and_rate_shock_zero_breaches`: Full 2-year stress runs on `adversarial_crash.csv` and `adversarial_rate_shock.csv` yield `0` breaches and `0.00` conservation error.
- `test_unseen_override_tickers_and_sixth_risk_band`: Runtime injection of unseen tickers (`BIL`, `AGG`, `NVDA`) and an unseen 6th risk band (`barbell_income`) finishes with `0` breaches.
- `test_malformed_market_data_with_halts_and_duplicates`: Verifies graceful handling of `NaN` halts, `0.0` prices, duplicate dates, and unparseable date rows.
- `test_parallel_workers_parity_and_checkpoint_resume`: Verifies exact state parity between `workers=1` and `workers=2`, plus bit-for-bit identical recovery after killing at tick 60 (`checkpoint_every=25`) and resuming to tick 100.
- `test_duplicate_tick_dispatch_never_double_fills`: Verifies duplicate commit attempts produce zero double-fills.

### 4. Production Docker & Offline Verification
- Built clean `--no-cache` image `yubi-pms:submission` (`python:3.13.3-slim-bookworm` + `uv:0.13.10`, 230 MB content size) installing 44 pinned runtime dependencies from `uv.lock` with `--no-dev --no-editable`.
- Confirmed dev/test tools and external data scrapers are absent inside the container (`--no-dev`).
- Verified two back-to-back offline (`--network none`) 50-account × 504-tick container runs (`20.81s` and `19.52s`, identical `Ret=6.08%`, `Sharpe=0.428`, `MaxDD=-2.48%`, `0` breaches, `0` double-fills, `0` conservation error, exit code `0`).
- Verified offline `--market-data /app/data/adversarial_crash.csv` override inside Docker (`18.97s`, `Ret=+3.82%` / `MaxDD=-10.14%` vs. `-1.58%` / `-21.49%` Suitability BH and `-7.69%` / `-37.47%` Equal-Weight BH, `0` breaches).

## Explicitly Not Tested
- Live network calls to `--llm-mode ollama` or external `--llm-mode api` endpoints (optional adapters intentionally excluded from deterministic CI/evaluation path).
- Full `10x` (500-client) cluster-scale load testing (analyzed theoretically and from single-node profiling in `PERFORMANCE.md` and `SUBMISSION.md §7`).
