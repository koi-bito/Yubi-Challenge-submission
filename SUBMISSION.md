Submission Header: Problem 5 – Autonomous Portfolio Management System
Candidate Name: Kunal Aggarwal
Institution & Roll Identifier: Vellore Institute of Technology | 23BCE10544
GitHub Repository Link: https://github.com/koi-bito/Yubi-Challenge-submission
Target Commit Hash: [PENDING]

# 1. Problem Definition

Manage 50 heterogeneous client accounts continuously over a 2-year (504-trading-day) horizon across equities, sovereign bonds, IG/HY credit, and T-bills with **zero compliance breaches, unsuitable trades, or double-fills**. The core challenge is guaranteeing suitability invariants not only on discretionary trades, but under passive market drift, T+N settlement rules, parallel execution, and mid-run failures.

# 2. Solution Approach with Use Case

**User workflow:**

1. Operator supplies market prices, asset metadata, 50 client profiles, and declarative risk-band rules (or runs bundled defaults via `docker run --rm --network none yubi-pms:submission`).
2. Each tick, `SimulationClock` settles matured T+N receivables and slices strictly past-and-current prices (`<= tick`).
3. `DriftDetector` inspects mark-to-market holdings and injects remediation constraints into `PortfolioConstruction`.
4. A fail-closed `ComplianceGate` validates each atomic per-client batch; approved orders commit idempotently to `PortfolioLedger`, logging all proposals, vetoes, and fills to SQLite/JSONL.

**Key trade-off:** Keep the 25,200-decision hot loop deterministic (`numpy`/`Decimal` + YAML rules) and isolate LLMs in an optional off-by-default adapter (`--llm-mode off|ollama|api`), sacrificing per-tick LLM prose for offline reproducibility, `~12–18s` execution, and provable safety across an 11-package runtime image (`0` CVEs in `pip-audit`).

# 3. User Interface Design

Headless CLI (`yubi-pms`) printing benchmark/invariant metrics and gating exit code (`0` iff all invariants pass), paired with a queryable SQLite/JSONL audit inspector (`python -m sim.audit_cli`).

# 4. System Architecture & Technical Approach

Orchestrated as a pure-Python typed finite-state pipeline (`_execute_state_machine` in `src/agents/pipeline.py`: `drift_enrich -> construction -> compliance_gate -> [execution_prepare | construction retry (max 2) | fallback_remediation | fail_closed_halt]`). `LangGraph` was pruned in Phase 6, removing 32 transitive runtime packages.

- **Math & Strategy Formulation:** Because the correlated Student-$t$ ($\nu=5$) GARCH(1,1) simulator has i.i.d. drifts (`momentum` 1d/5d/20d IC 95% CIs all straddle zero across 30 dev seeds `1..30`), directional momentum was dropped. `ResearchAgent` computes anti-lookahead EWMA volatility $\sigma_{i,t}$, shrunk PSD-projected covariance $\hat{\Sigma}_t$, and stress regime scaling. Construction allocates eligible assets $\mathcal{E}_c$ via inverse-volatility (`global_inv_vol`), solves $\arg\min_{w\in\mathcal{P}_c}\frac{1}{2}\|w-w^{\text{raw}}\|_2^2$ via 20-pass Dykstra projection onto each client's suitability polytope $\mathcal{P}_c$ (20 bps safety buffer), and suppresses turnover drag via `6%` spread-scaled tolerance bands, `0.75%` minimum trade thresholds, `25%` rebalance-to-edge steps, batch netting, and on-demand `T0` T-bill cash sweeps (`target_vol_mult` and `class_inv_vol` were tested and rejected under the dev Acceptance Gate).
- **Primitives:** `float64`/`numpy` handles rolling statistics once per tick; `Decimal` (cents/6-decimal shares) governs all compliance and double-entry accounting math to prevent float drift.

# 5. Invariants, Concurrency, Verification & Edge Conditions

- **Rule Hierarchy:** Tier 0 Solvency (`R01_NO_NEGATIVE_CASH`, `R02_NO_SHORT_SELLING`, `R03_ZERO_PRICE_HALT_GUARD`) > Tier 1 Suitability (`R04–R09`: equity %, liquid reserve, single-asset cap, horizon/portfolio duration, credit/HY caps, T+N settlement) > Tier 2 Turnover (`R10_DAILY_TURNOVER_CAP`). Passive drift remediation supersedes Tier 2.
- **Verification Rigor:** Tested across 248 automated tests including a `Hypothesis` `RuleBasedStateMachine` ledger reference model (80 × 35-step random interleavings), `workers=4` sequential parity, `workers=4` SIGKILL mid-run resume hash parity, contradictory-profile exclusion tests, and AST mutation testing (`257/257 = 100.00%` killed across `src/compliance/engine.py` and `src/ledger/store.py`).
- **Concurrency & Supply Chain:** Reproducible digest-pinned `Dockerfile` (`python:3.13.3-slim-bookworm` + `uv:0.13.10`, identical `--no-cache` image digest `sha256:130228a7455911ab82cbe8c4ee11694f4183c892a83216a7d8695652d848edf8`), committed CycloneDX SBOM (`sbom.cdx.json`), and clean `pip-audit` (`pip-audit-report.json`).

# 6. Empirical Benchmarks & Statistical Validation

### Headline Out-of-Sample Result — 30 Held-Out Seeds (`1000..1029`, 756,000 Client-Ticks, Frozen Config)

- **Frozen System:** Return `5.87% ± 2.78%`, Sharpe `0.342 ± 0.748`, Sortino `0.562 ± 1.133`, MaxDD **`-3.34% ± 1.18%`**, Calmar `3.084 ± 1.759`, fee drag `0.038% (2yr) / 0.019%/yr`, vetoes `0.000%`, **0 breaches / 0 double-fills / 0.00 conservation error**.
- **Suitability Static BH (`1000..1029`):** Return `5.63% ± 2.60%`, Sharpe `0.277 ± 0.687`, Sortino `0.455 ± 1.029`, MaxDD `-3.42% ± 1.25%` (unmonitored passive drift).
- **Equal-Weight Unconstrained BH (`1000..1029`):** Return `6.76% ± 4.50%`, Sharpe `0.350 ± 0.721`, MaxDD `-6.39% ± 2.57%` (violates client caps).
- **Paired Inference (`1000..1029`):** vs. Suitability BH: paired client `ΔSharpe = +0.065 (p=0.085)`, `JK-Memmel p=0.133`, `Ledoit-Wolf Bootstrap p=0.119`, `Politis-Romano Stationary Bootstrap ΔAggSharpe = +0.078 [-0.007, +0.156]`. vs. Phase 1 Momentum (`Sharpe 0.181 -> 0.342`): `JK-Memmel ΔSharpe = +0.187 (z=4.106, p=4.02e-5)`, `Ledoit-Wolf Bootstrap p=0.0005`. **Deflated Sharpe Ratio (`N=15` trials):** `0.9907` (`Active PSR vs. P1 = 0.9999`).

### Development Seeds (`1..30`, Phase 1–4) & 5-Seed Latency Suite (`42, 101, 202, 303, 404`)

- **Dev Seeds (`1..30`):** Phase 1 (`5.66% / 0.330 / 0.289%/yr`) -> Final Frozen (`6.08% ± 2.28% / 0.412 ± 0.600 / 0.018%/yr`, `JK-Memmel vs P1 ΔSharpe=+0.093 p=0.046`, `Abs DSR=0.9969`); time-shuffle & zero-drift null tests confirm zero overfit alpha; flat fee sensitivity (`2.5 / 5.0 / 10.0 bps`) stays profitable (`Sharpe 0.413 / 0.408 / 0.398`, `Fee 0.021% / 0.042% / 0.083%/yr`).
- **5-Seed Runtime (`42..404`, post-LangGraph removal):** Return `6.47% ± 5.29%`, Sharpe `0.315 ± 1.087`, MaxDD `-3.40% ± 1.33%`, FeeDrag `0.041% (2yr)`, `p50=0.194ms`, `p95=0.413ms`, `p99=0.515ms`, `1383.7 client-ticks/s`, Seed 42 `workers=4` (`18.33s`) vs `workers=1` (`18.49s`, cut from `37.93s`) = `1.01x` speedup.

# 7. Trade-Off Analysis & Scalability Limits

Cutting LangGraph halved single-worker wall time (`37.93s -> 18.49s`), leaving fixed tick-barrier IPC pickling and single-coordinator SQLite WAL commits as the floor (`1.01x` speedup across 4 workers at 50 accounts; full risk/limitation catalogue in `LIMITATIONS.md`). At **10× scale** (500 accounts × 50 assets), coordinator serialization and SQLite barrier commits saturate one core; scaling further requires `multiprocessing.shared_memory` price/weight matrices and batched Parquet/DuckDB audit sinks.

# 8. AI Assistance Audit Log

- **Tools used:** Claude (architecture planning, trap-finding & reviews), Gemini/Antigravity (implementation, Phase 1–7 quantitative overhaul, Hypothesis/AST verification & debugging), `ruff`, `mypy --strict`, `pytest`, `pip-audit`, `hypothesis`, and `uv`.
- **Flawed AI Logic Caught & Fixed:** (1) Initial AI `optimizer.py` hit **15.12% vetoes** and **1.68% fee drag** from asymmetric sell/buy scaling, 1.5% deadbands, and `T0` headroom double-counting -> cut to `0.00%` / `0.60%` (`0.29%/yr`). (2) Phase 1–2 audit (`attr1.db` + CRN) showed momentum IC was pure zero-mean noise (`-7.7 bps` Sharpe) and naive wide deadbands trapped `ultra_conservative` accounts in `11.8%` `0%`-yield cash -> fixed via cash sweeps, on-demand `T0` sales, `6%` spread-scaled bands, netting, and inverse-vol (`0.019%/yr` held-out fee drag). (3) Sequential benchmark runs uncovered stale `{run_id}.db` / WAL poisoning `DUPLICATE_SKIPPED` rows when `resume=False` -> fixed artifact reset + regression test in `src/sim/runner.py`.
