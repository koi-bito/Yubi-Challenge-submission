# Testing & Invariant Verification Report

## Automated Test Suite & Quality Gates (`uv run pytest -v`)
- **Collection Scope:** `248` tests (`36` unit/property, `2` full-horizon invariants, `210` adversarial/fuzz/parallel/crash-resume) verified alongside `uv run ruff check src tests scripts`, `uv run ruff format --check src tests scripts`, and `uv run mypy src tests scripts` (`54 source files`).

### 1. Unit & Stateful Property Tests (`tests/unit/`) — 36 tests
- **Compliance & Boundary Coverage (`test_compliance_engine.py`, 20 tests):** Atomic multi-order cash checks (`R01`), passive drift detection & `HOLD` blocking (`R_DRIFT_UNREMEDIATED`), breach-reducing sell allowance vs. ineligible pairing, Tier 1 remediation overriding Tier 2 turnover cap, `FAIL_CLOSED_BLOCK` on exception, `R03` halted-ticker blocking, exact drift tolerance boundary checks (`test_detect_drift_exact_boundaries`), and 12 parametrized evaluation cases (`12/12`).
- **Ledger Stateful Reference Model (`test_stateful_ledger.py`, `LedgerReferenceMachine`):** Hypothesis `RuleBasedStateMachine` executing 80 random sequences of up to 35 interleaved `propose`, `approve`, `fill`, `advance_settlements`, `crash`, and `resume` transitions checked step-by-step against an independent `Decimal` cash/position reference model.
- **Quantitative & Harness Correctness:** `test_evaluation_and_ic.py` (4 tests: CRN identical market paths, held-out guard `assert_seeds_allowed`, Student-$t$ CDF/CI, `market_data_from_dataframe` CSV parity), `test_cost_reduction.py` (3 tests: fungible `T0` + same-ticker netting, cash sweep, micro-trade suppression), `test_vol_targeting.py` (3 tests: EWMA covariance PSD/anti-lookahead, `class_inv_vol`, `target_vol_mult` clipping inside suitability caps), and `test_stats_suite.py` (4 tests: JK-Memmel, Ledoit-Wolf HAC & studentized bootstrap, Politis-Romano stationary bootstrap, Bailey-López de Prado DSR, and return-permutation null preservation).

### 2. Full-Horizon Invariant Suite (`tests/invariant/`) — 2 tests
- `test_two_year_fifty_client_zero_breaches_and_conservation`: Full `50` clients × `504` ticks (`25,200` client-ticks) completes with `0` active breaches, `0` unresolved drift breaches, `0` double-fills, and `max_conservation_error == 0`.
- `test_mid_run_compliance_exception_executes_zero_trades`: Fault injection at tick 50 halts all 10 client executions cleanly with zero `EXECUTED` records.

### 3. Adversarial, Concurrency & Crash-Recovery Suite (`tests/adversarial/`) — 210 tests
- **Overrides, Stress Regimes & Schema Fuzz (`test_adversarial_and_overrides.py`, `test_config_fuzz.py`):** 200 config-fuzz tests plus full 2-year stress runs on `adversarial_crash.csv` and `adversarial_rate_shock.csv`, unseen runtime tickers (`BIL`, `AGG`, `NVDA`) + 6th risk band (`barbell_income`), malformed CSV (`NaN` halts, `0.0` prices, duplicate/unparseable dates), and duplicate dispatch idempotency.
- **Workers=4 Parity, SIGKILL Crash-Resume & Contradictory Profiles (`test_crash_resume_hash.py`, `test_phase5_verification.py`):** Exact bit-for-bit final state/NAV parity between `workers=1` and `workers=4` across 50 clients; live subprocess SIGKILL mid-run at `--workers 4` (`checkpoint_every=25`) resuming with bit-for-bit identical checkpoint hash; contradictory all-excluded / zero-equity profiles (`0` breaches); and stale `{run_id}.db` reset verification on `resume=False` re-runs (`0` `DUPLICATE_SKIPPED` rows).

### 4. AST Mutation Testing (`scripts/mutation_test.py`)
- Executed programmatic behavioral AST mutation (`outputs/diagnostics/phase5_mutation_report.json`) across `src/compliance/engine.py` and `src/ledger/store.py`: **`257 / 257` mutants killed (100.00% mutation score, `0` survivors)** — `210/210` in `src/compliance/engine.py` and `47/47` in `src/ledger/store.py`.

### 5. Supply Chain & Reproducible Offline Docker Verification
- **Dependency Audit & SBOM:** `LangGraph` pruned; runtime production environment holds **11 pinned dependencies** (`outputs/prod-requirements.txt`), CycloneDX SBOM committed at `sbom.cdx.json`, and `pip-audit-report.json` reports **0 known vulnerabilities**.
- **Reproducible Double Build:** Two clean `--no-cache` builds of digest-pinned `Dockerfile` (`python:3.13.3-slim-bookworm` + `uv:0.13.10`, `--provenance=false`, `rewrite-timestamp=true`, `SOURCE_DATE_EPOCH=1735689600`) produced bit-for-bit identical image digests: `sha256:130228a7455911ab82cbe8c4ee11694f4183c892a83216a7d8695652d848edf8`.
- **Offline Container Verification (`--network none`):**
  - Default bundled dataset (`sample_market.csv`): `12.91s` (`1951.4/s`), `p50=0.184 ms`, `p99=0.485 ms`, `Ret=7.31%`, `Sharpe=0.645`, `MaxDD=-2.80%`, `FeeDrag=0.048%`, `VetoRate=0.00%`, `ActiveBreaches=0`, `DoubleFills=0`, `MaxConservationErr=0`, `PASS=True`.
  - Adversarial crash override (`--market-data /app/data/adversarial_crash.csv`): `12.16s` (`2071.8/s`), `Ret=1.60%`, `Sharpe=-0.119`, `MaxDD=-16.06%` (vs. `-1.58% / -21.49%` Suitability BH and `-7.69% / -37.47%` Equal-Weight BH), `FeeDrag=0.062%`, `PASS=True`.

## Explicitly Not Tested
- Live network calls to `--llm-mode ollama` or external `--llm-mode api` endpoints (optional adapters intentionally excluded from deterministic CI and the 11-dependency runtime image).
- Full `10x` (500-client) cluster-scale load testing (analyzed from single-node profiling in `docs/PERFORMANCE.md` and `LIMITATIONS.md`).
