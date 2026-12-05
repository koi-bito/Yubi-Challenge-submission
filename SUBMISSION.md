Submission Header: Problem 5 – Autonomous Portfolio Management System
Candidate Name: Kunal Aggarwal
Institution & Roll Identifier: Vellore Institute of Technology | 23BCE10544
GitHub Repository Link: https://github.com/koi-bito/Yubi-Challenge-submission
Target Commit Hash: [PENDING]

# 1. Problem Definition

Manage 50 heterogeneous client accounts over a 2-year (504-trading-day) horizon across equities, sovereign bonds, IG/HY credit, and T-bills with **zero compliance breaches, unsuitable trades, or double-fills**, guaranteeing invariants under active trades, passive market drift, T+N settlement, parallel execution, and crashes.

# 2. Solution Approach with Use Case

1. **Inputs/Run:** Execute `make run` (`run: build`, offline `--network none`) or inject custom CSV/YAML/JSON inputs via CLI flags.
2. **Tick Progression:** `SimulationClock` settles matured T+N receivables and exposes strictly past-and-current prices (`<= tick`).
3. **Drift & Allocation:** `DriftDetector` feeds mark-to-market remediation bounds to `PortfolioConstruction`; `ComplianceGate` validates atomic per-client batches and commits approved orders idempotently to `PortfolioLedger` (SQLite/JSONL).

**Key trade-off:** Deterministic hot loop (`numpy`/`Decimal` + YAML rules) with off-by-default `--llm-mode`, prioritizing offline determinism, `12.18s` Linux Docker runtime (`18.33s` Windows host), and an 11-package `--no-dev` image (`0` CVEs in `pip-audit`) over per-tick LLM prose.

# 3. User Interface Design

Headless CLI (`yubi-pms`) gating exit code `0` on invariant pass, SQLite/JSONL audit inspector (`python -m sim.audit_cli`), and containerized `make run` / `make test`.

# 4. System Architecture & Technical Approach

Orchestrated as a pure-Python typed finite-state pipeline (`_execute_state_machine` in `src/agents/pipeline.py`: `drift_enrich -> construction -> compliance_gate -> [execution_prepare | construction retry (max 2) | fallback_remediation | fail_closed_halt]`). `LangGraph` was removed in Phase 6, pruning 32 transitive runtime packages.

- **Math & Strategy Formulation:** Because the Student-$t$ ($\nu=5$) GARCH(1,1) simulator has i.i.d. drifts (`momentum` 1d/5d/20d IC 95% CIs all straddle zero across 30 dev seeds `1..30`), directional momentum was dropped. `ResearchAgent` computes anti-lookahead EWMA volatility $\sigma_{i,t}$, shrunk PSD covariance $\hat{\Sigma}_t$, and stress regime scaling. Construction allocates eligible assets $\mathcal{E}_c$ via inverse-volatility (`global_inv_vol`), solves $\arg\min_{w\in\mathcal{P}_c}\frac{1}{2}\|w-w^{\text{raw}}\|_2^2$ via 20-pass Dykstra projection onto each client's suitability polytope $\mathcal{P}_c$ (20 bps safety buffer), and suppresses turnover drag via `6%` spread-scaled tolerance bands, `0.75%` minimum trade thresholds, `25%` edge steps, batch netting, and on-demand `T0` cash sweeps (`target_vol_mult` and `class_inv_vol` failed the dev gate and were rejected).
- **Primitives:** `float64`/`numpy` handles rolling statistics once per tick; `Decimal` governs compliance and double-entry accounting math to prevent float drift.

# 5. Invariants, Concurrency, Verification & Edge Conditions

- **Rule Hierarchy:** Tier 0 Solvency (`R01–R03`) > Tier 1 Suitability (`R04–R09`: equity %, liquid reserve, single-asset cap, duration, credit/HY caps, T+N settlement) > Tier 2 Turnover (`R10`). Passive drift remediation supersedes Tier 2.
- **Verification Rigor:** Verified across 248 automated tests including Hypothesis `RuleBasedStateMachine` ledger tests (`80 × 35` steps asserting `ok == expected.allowed`), `workers=4` sequential parity, `workers=4` SIGKILL resume hash parity, contradictory-profile tests, and targeted AST mutation (`257/257` killed, `0` timeouts, `0` survivors across `compliance/engine.py` and `ledger/store.py`). Because construction enforces polytope bounds before proposing, live normal vetoes are `0/25,200`; gate enforcement is proven directly by the state-machine, boundary, adversarial, and `210` compliance-mutant suites.
- **Supply Chain:** Multi-stage digest-pinned `Dockerfile` (`python:3.13.3-slim-bookworm` + `uv:0.13.10`; `--target test` isolated from `--no-dev` `runtime` stage, digest `sha256:8be161038bd81eccd6ddcd2f7224826a7b0e85e1d9d8d0f4de672187811bd4ba`), `sbom.cdx.json`, and `pip-audit-report.json`.

# 6. Empirical Benchmarks & Statistical Validation

### Headline Out-of-Sample Result — 30 Held-Out Seeds (`1000..1029`, 756,000 Client-Ticks, Frozen Config)

**Held-out verdict (`1000..1029`):** **Statistically a tie with `Suitability Static BH`** (`p = 0.085` paired `t`-test, `p = 0.133` JK-Memmel, `p = 0.119` Ledoit-Wolf bootstrap) — consistent with Phase 1's proof of zero predictable drift alpha in i.i.d. GARCH-GBM — paired with **`0.019%/yr` fee drag** (`94%` below Phase 1) and **`0` breaches / `0` double-fills** over `756,000` client-ticks.

- **Frozen System (`1000..1029`):** Return `5.87% ± 2.78%`, Sharpe `0.342 ± 0.748`, Sortino `0.562 ± 1.133`, MaxDD **`-3.34% ± 1.18%`**, Calmar `3.084 ± 1.759`, fee drag `0.038% (2yr) / 0.019%/yr`, vetoes `0.000%`.
- **Suitability Static BH (`1000..1029`):** Return `5.63% ± 2.60%`, Sharpe `0.277 ± 0.687`, Sortino `0.455 ± 1.029`, MaxDD `-3.42% ± 1.25%` (unmonitored passive drift).
- **Equal-Weight Unconstrained BH (`1000..1029`):** Return `6.76% ± 4.50%`, Sharpe `0.350 ± 0.721`, MaxDD `-6.39% ± 2.57%` (violates client caps).
- **Paired Inference (`1000..1029`, `15,090` days):** vs. Suitability BH `ΔSharpe = +0.065 (p=0.085)`, `JK-Memmel p=0.133`, `Ledoit-Wolf Boot p=0.119`, `StatBoot ΔAggSharpe = +0.078 [-0.007, +0.156]`. vs. Phase 1 Momentum (`Sharpe 0.181 -> 0.342`): `JK-Memmel ΔSharpe = +0.187 (z=4.106, p=4.02e-5)`, `LW-Boot p=0.0005`. **Deflated Sharpe Ratio (`N=15` dev trials):** `0.9907`.

### Development Seeds (`1..30`) & Runtime Profiling Only (`5` Seeds `42..404`)

- **Dev Seeds (`1..30`, Phase 1–4):** Phase 1 (`5.66% / 0.330 / 0.289%/yr`) -> Frozen (`6.08% ± 2.28% / 0.412 ± 0.600 / 0.018%/yr`, `JK-Memmel vs SuitBH p=0.943` tie; `JK-Memmel vs P1 ΔSharpe=+0.093 p=0.046`, `Abs DSR=0.9969`); time-shuffle & zero-drift null tests confirm zero overfit alpha; flat fee sensitivity (`2.5 / 5.0 / 10.0 bps` -> `Sharpe 0.413 / 0.408 / 0.398`, `Fee 0.021% / 0.042% / 0.083%/yr`; at `10 bps`, `ΔSharpe=-0.0095`).
- **Runtime Only (`5` seeds `42..404`, not a financial claim):** Windows 11 host (`workers=4`, spawn): `p50=0.194ms`, `p95=0.413ms`, `p99=0.515ms`, `1383.7 client-ticks/s`; Seed 42 `workers=4` (`18.33s`) vs `workers=1` (`18.49s`, halved from `37.93s`) = `1.01x`. Linux Docker (`--network none`, `workers=4`, `sample_market.csv`): `12.18s` (`2069.3/s`, `fork` VM; `11.44s` on `adversarial_crash.csv`).

# 7. Trade-Off Analysis & Scalability Limits

Cutting LangGraph halved Windows `workers=1` time (`37.93s -> 18.49s`), leaving tick-barrier IPC pickling and single-coordinator SQLite WAL commits as the bottleneck (`1.01x` at `workers=4`; full catalogue in `LIMITATIONS.md`). Scaling 10× (500 accounts × 50 assets) requires `multiprocessing.shared_memory` matrices and batched Parquet/DuckDB audit sinks.

# 8. AI Assistance Audit Log

- **Tools used:** Claude (planning/reviews), Gemini/Antigravity (Phases 1–7 engineering, verification, packaging), `ruff`, `mypy`, `pytest`, `hypothesis`, `pip-audit`, `uv`.
- **Bugs Caught:** (1) Unscaled sells & `T0` headroom double-counting caused `15.12%` vetoes -> cut to `0.00%`. (2) `attr1.db` + CRN exposed momentum IC as zero-mean noise and `ultra_conservative` `11.8%` cash trap -> fixed via cash sweeps, `6%` bands, netting, and inverse-vol (`0.019%/yr` held-out drag). (3) Sequential runs caught stale `{run_id}.db` `DUPLICATE_SKIPPED` state when `resume=False` -> fixed reset + test in `runner.py`.
