Submission Header: Problem 5 – Autonomous Portfolio Management System
Candidate Name: Kunal Aggarwal
Institution & Roll Identifier: Vellore Institute of Technology | 23BCE10544
GitHub Repository Link: https://github.com/koi-bito/Yubi-Challenge-submission
Target Commit Hash: 147e531 (HEAD differs only by this line)

# 1. Problem Definition

Manage 50 heterogeneous client accounts over a 2-year (504-trading-day) horizon across equities, sovereign bonds, IG/HY credit, and T-bills with **zero compliance breaches, unsuitable trades, or double-fills**, guaranteeing invariants under active trades, passive market drift, T+N settlement, parallel execution, and crashes.

# 2. Solution Approach with Use Case

1. **Inputs/Run:** Execute `make run` (`run: build`, offline `--network none`) or inject custom CSV/YAML/JSON inputs via CLI flags.
2. **Tick Progression:** `SimulationClock` settles matured T+N receivables and exposes strictly past-and-current prices (`<= tick`).
3. **Drift & Allocation:** `DriftDetector` feeds mark-to-market remediation bounds to `PortfolioConstruction`; `ComplianceGate` validates atomic per-client batches and commits approved orders idempotently to `PortfolioLedger` (SQLite/JSONL).

# 3. User Interface Design

Headless CLI (`yubi-pms`) gating exit code `0` on invariant pass, SQLite/JSONL audit inspector (`python -m sim.audit_cli`), and containerized `make run` / `make test`.

# 4. System Architecture & Technical Approach

Pure-Python typed finite-state pipeline (`_execute_state_machine` in `src/agents/pipeline.py`: `drift_enrich -> construction -> compliance_gate -> [execution_prepare | retry (max 2) | fallback_remediation | fail_closed_halt]`, zero `LangGraph` dependencies).

- **Math:** `ResearchAgent` computes anti-lookahead EWMA volatility $\sigma_{i,t}$, shrunk PSD covariance $\hat{\Sigma}_t$, and stress scaling. Construction allocates eligible assets $\mathcal{E}_c$ via inverse-volatility (`global_inv_vol`), solves $\arg\min_{w\in\mathcal{P}_c}\frac{1}{2}\|w-w^{\text{raw}}\|_2^2$ via 20-pass Dykstra projection (20 bps safety buffer), and limits turnover via `6%` spread-scaled bands, `0.75%` min-trade threshold, `25%` edge steps, batch netting, and on-demand `T0` cash sweeps.
- **Primitives:** `float64`/`numpy` for rolling statistics; `Decimal` for compliance and double-entry accounting.

# 5. Invariants, Concurrency, Verification & Edge Conditions

- **Rule Hierarchy:** Tier 0 Solvency (`R01–R03`) > Tier 1 Suitability (`R04–R09`: equity %, liquid reserve, single-asset cap, duration, credit/HY caps, T+N settlement) > Tier 2 Turnover (`R10`). Passive drift remediation supersedes Tier 2.
- **Verification Rigor:** Verified across 248 automated tests including Hypothesis `RuleBasedStateMachine` ledger tests (`80 × 35` steps asserting `ok == expected.allowed`), `workers=4` sequential parity, `workers=4` SIGKILL resume hash parity, contradictory-profile tests, and targeted AST mutation (`257/257` killed, `0` timeouts, `0` survivors across `compliance/engine.py` and `ledger/store.py`). Because construction enforces polytope bounds before proposing, live normal vetoes are `0/25,200`; gate enforcement is proven directly by the state-machine, boundary, adversarial, and `210` compliance-mutant suites.
- **Supply Chain:** Multi-stage digest-pinned `Dockerfile` (`python:3.13.3-slim-bookworm` + `uv:0.13.10`; `--target test` isolated from `--no-dev` `runtime` stage, digest `sha256:8be161038bd81eccd6ddcd2f7224826a7b0e85e1d9d8d0f4de672187811bd4ba`), `sbom.cdx.json`, and `pip-audit-report.json`.

# 6. Empirical Benchmarks & Statistical Validation

### 30 Held-Out Seeds (`1000..1029`, 756,000 Client-Ticks, Frozen Config)

| Strategy | Return | Sharpe | Sortino | MaxDD | Calmar | Fee/yr | Breaches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Frozen System** | `5.87% ± 2.78%` | `0.342 ± 0.748` | `0.562 ± 1.133` | **`-3.34% ± 1.18%`** | `3.084` | **`0.019%`** | **0** |
| **Suitability BH** | `5.63% ± 2.60%` | `0.277 ± 0.687` | `0.455 ± 1.029` | `-3.42% ± 1.25%` | — | `0.000%` | Passive drift |
| **Equal-Weight BH** | `6.76% ± 4.50%` | `0.350 ± 0.721` | — | `-6.39% ± 2.57%` | — | `0.000%` | Violates caps |

- **Paired inference (`1000..1029`, `15,090` days):** Statistically a **tie with `Suitability Static BH`** (`ΔSharpe=+0.065, p=0.085`; `JK-Memmel p=0.133`, `LW-Boot p=0.119`, `StatBoot ΔAggSharpe=+0.078 [-0.007, +0.156]`), beating Phase 1 momentum (`JKM ΔSharpe=+0.187, p=4.02e-5`; `DSR=0.9907`, `N=15`); see `docs/PERFORMANCE.md` for `1..30` dev stats, null/cost sensitivity, and runtime benchmarks.

# 7. Trade-Off Analysis & Scalability Limits

Tick-barrier IPC pickling and single-writer SQLite WAL commits cap `workers=4` scaling (`1.01x`; `10×` needs `shared_memory` and Parquet/DuckDB — see `LIMITATIONS.md`).

# 8. AI Assistance Audit Log

- **Tools used:** Claude (planning/reviews), Gemini/Antigravity (Phases 1–7 engineering, verification, packaging), `ruff`, `mypy`, `pytest`, `hypothesis`, `pip-audit`, `uv`.
- **Bugs Caught:** (1) Unscaled sells & `T0` headroom double-counting caused `15.12%` vetoes -> cut to `0.00%`. (2) `attr1.db` + CRN exposed momentum IC as zero-mean noise and `ultra_conservative` `11.8%` cash trap -> fixed via cash sweeps, `6%` bands, netting, and inverse-vol (`0.019%/yr` held-out drag). (3) Sequential runs caught stale `{run_id}.db` `DUPLICATE_SKIPPED` state when `resume=False` -> fixed reset + test in `runner.py`.
