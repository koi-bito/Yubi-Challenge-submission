Submission Header: Problem 5 – Autonomous Portfolio Management System
Candidate Name: Kunal Aggarwal
Institution & Roll Identifier: Vellore Institute of Technology | 23BCE10544
GitHub Repository Link: https://github.com/koi-bito/Yubi-Challenge-submission
Target Commit Hash: [PENDING]

# 1. Problem Definition

Manage 50 heterogeneous client accounts continuously over a 2-year (504-trading-day) horizon across equities, sovereign bonds, IG/HY credit, and T-bills with **zero compliance breaches, unsuitable trades, or double-fills**. The core challenge is guaranteeing suitability invariants not only on discretionary trades, but under passive market drift, T+N settlement rules, parallel execution, and mid-run failures.

# 2. Solution Approach with Use Case

**User workflow:**

1. Operator supplies market prices, asset metadata, 50 client profiles, and declarative risk-band rules (or runs bundled defaults via `docker run`).
2. Each tick, `SimulationClock` settles matured T+N receivables and slices strictly past-and-current prices (`<= tick`).
3. `DriftDetector` inspects mark-to-market holdings and injects remediation constraints into `PortfolioConstruction`.
4. A fail-closed `ComplianceGate` validates each atomic per-client batch; approved orders commit idempotently to `PortfolioLedger`, logging all proposals, vetoes, and fills to SQLite/JSONL.

**Key trade-off:** Keep the 25,200-decision hot loop deterministic (`numpy`/`Decimal` + YAML rules) and isolate LLMs in an optional off-by-default adapter (`--llm-mode off|ollama|api`), sacrificing per-tick LLM prose for offline reproducibility, `<30s` execution, and provable safety.

# 3. User Interface Design

Headless CLI (`yubi-pms`) printing benchmark/invariant metrics and gating exit code (`0` iff all invariants pass), paired with a queryable SQLite/JSONL audit inspector (`python -m sim.audit_cli`).

# 4. System Architecture & Technical Approach

Orchestrated as a typed `LangGraph` `StateGraph` (`drift_enrich -> construction -> compliance_gate -> [execution_prepare | construction retry (max 2) | fallback_remediation | fail_closed_halt]`).

- **Math formulation:** `ResearchAgent` computes EWMA volatility $\sigma_{i,t}$, 15d/60d trend $m_{i,t}$, and stress damper $\gamma_t \in [0.45,1]$. Construction scores eligible assets $\mathcal{E}_c$ via $s_{i,t}=\max(0.1,1+0.35m_{i,t})/\sigma_{i,t}$ and solves $\arg\min_{w\in\mathcal{P}_c}\frac{1}{2}\|w-w^{\text{raw}}\|_2^2$ by 20-pass Dykstra projection onto each client's suitability polytope $\mathcal{P}_c$ (with a 20 bps safety buffer).
- **Primitives:** `float64`/`numpy` handles rolling statistics once per tick; `Decimal` (cents/6-decimal shares) governs all compliance and double-entry accounting math to prevent float drift.

# 5. Invariants, Concurrency & Edge Conditions

- **Rule Hierarchy:** Tier 0 Solvency (`R01_NO_NEGATIVE_CASH`, `R02_NO_SHORT_SELLING`, `R03_ZERO_PRICE_HALT_GUARD`) > Tier 1 Suitability (`R04–R09`: equity %, liquid reserve, single-asset cap, horizon/portfolio duration, credit/HY caps, T+N settlement) > Tier 2 Turnover (`R10_DAILY_TURNOVER_CAP`). Passive drift remediation supersedes Tier 2.
- **Edges:** Atomic batch checks prevent joint cash overdraws; breach-reducing sells (`post < pre`, no new breach) are permitted; halted (`NaN`/`<=0`) tickers block trades while falling back to `last_known_prices` for valuation; gate exceptions fail closed (`HOLD`).
- **Concurrency & Recovery:** A warm `ProcessPoolExecutor` evaluates client shards behind tick barriers; a single coordinator commits SQLite WAL updates with `(run_id, tick, client_id, seq, side, ticker)` idempotency keys (`0` double-fills, exact `NAV` conservation, bit-for-bit crash-resume).

# 6. Empirical Benchmarks & Performance Metrics

Across **5 Student-t ($\nu=5$) GARCH seeds** (`42, 101, 202, 303, 404`; 126,000 client-ticks, Win11 16 GB RAM, Python 3.13, `1–18 bps` spread + `1 bps` fee, `r_f=4.4%`):

- **System:** Return `5.89% ± 5.52%`, Sharpe `0.172 ± 1.114`, Sortino `0.550 ± 1.848`, MaxDD **`-3.22% ± 1.38%`**, Calmar `2.943 ± 2.452`, fee drag `0.60% ± 0.02%`, vetoes `0.00%`.
- **Suitability Static BH:** Return `6.46% ± 5.73%`, Sharpe `0.244 ± 1.078`, Sortino `0.568 ± 1.688`, MaxDD `-3.47% ± 1.25%`.
- **Equal-Weight Unconstrained BH:** Return `7.92% ± 9.51%`, Sharpe `0.249 ± 1.151`, MaxDD `-6.68% ± 2.15%`.
- **Latency & Speedup:** `p50=1.535ms`, `p95=2.279ms`, `p99=2.646ms`; `workers=4` (`25.51s`, `987.8 client-ticks/s`) vs `workers=1` (`37.93s`) yields **`1.49x` speedup**, **0 breaches, 0 double-fills, 0.00 ledger error**.

# 7. Trade-Off Analysis & Scalability Limits

Tick-barrier IPC pickling and single-coordinator SQLite writes limit 4-core speedup to `1.49x`. At **10× scale** (500 accounts × 50 assets), coordinator serialization and SQLite barrier commits saturate one core. **Remediation architecture:** shared-memory NumPy price/weight matrices (`multiprocessing.shared_memory`), persistent client-sharded worker pools with lock-free buffers, and batched Parquet/DuckDB audit writes.

# 8. AI Assistance Audit Log

- **Tools used:** Claude (architecture planning, trap-finding & reviews), Gemini/Antigravity (implementation, testing & debugging), `ruff`, `mypy --strict`, `pytest`, and `uv`.
- **Flawed AI Logic Caught & Fixed:** Initial runs hit **15.12% compliance vetoes (4,488/29,688)** and **1.68% fee drag**. Querying the audit DB showed AI-written `optimizer.py` scaled only buys (not sells) under `R10`, used asymmetric 1.5% deadbands causing `R04` overshoots, and double-counted `T0` T-bill sells inside non-T0 buying headroom (`R05`). Jointly scaling sells/buys, excluding `tbill_cash` sells from headroom, and widening deadbands to 3.5% cut vetoes to **0.00%** and fee drag to **0.60%**.
