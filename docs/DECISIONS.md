# Architecture Decision Records (ADRs)

## ADR-001: Deterministic Multi-Agent Hot Loop with Optional Decoupled LLM Adapter
- **Context:** Managing 50 accounts × 504 ticks (25,200 decisions) inside an offline-safe, `< 3 min` Docker container with zero compliance breaches.
- **Decision:** Keep all four pipeline stages (`Research`, `Construction`, `ComplianceGate`, `Execution`) inside a deterministic pure-Python typed state machine (`_execute_state_machine`); isolate LLMs behind `--llm-mode off|ollama|api` (default `off`).
- **Trade-off:** Trades narrative per-tick LLM reasoning for `~12–18s` deterministic execution, 0 external API dependencies, and mathematically verifiable invariants.

## ADR-002: Custom `SimulationClock` + `PortfolioLedger` over `backtrader`/`zipline`
- **Context:** Needed 50 heterogeneous multi-asset client ledgers, `Decimal` accounting, and T+N settlement tracking on Python 3.13.
- **Decision:** Built a lightweight ~150-line `SimulationClock` and SQLite-backed `PortfolioLedger` over a correlated Student-t GARCH synthetic market generator rather than depending on live external scrapers.
- **Trade-off:** Avoids fragile dependency pins and single-account framework assumptions while giving exact control over anti-lookahead slicing and `Decimal` conservation.

## ADR-003: Multi-Asset Universe & Declarative Rule Hierarchy (YAML + Pydantic)
- **Context:** Suitability rules ("duration", "credit rating", "liquidity tier", "unseen risk band") require structured asset attributes and clear rule precedence.
- **Decision:** Modeled 10 instruments across 5 classes and 3 rule tiers: Tier 0 Solvency (`R01–R03`) > Tier 1 Suitability (`R04–R09`) > Tier 2 Soft Turnover (`R10`), loaded from YAML/JSON via `--rules`/`--assets`.
- **Trade-off:** Slightly higher schema complexity, enabling live constraint changes (e.g., adding a 6th risk band via `--rules`) with zero code edits.

## ADR-004: Settled-Cash Buying Power vs. Effective-Cash Liquidity Reserve
- **Context:** Equities settle `T+1`, IG credit `T+2`, HY credit `T+3`, while T-bills settle `T+0`.
- **Decision:** `R01_NO_NEGATIVE_CASH` enforces `settled_cash >= 0` on buys (preventing free-riding), while `R05_MIN_LIQUID_RESERVE_PCT` counts `settled_cash + pending_receivables + T0_tbills` so remediation sells resolve cash deficits on the same tick.

## ADR-005: Warm `ProcessPoolExecutor` + Single-Coordinator Ledger Writer
- **Context:** CPU-bound per-client optimization would hit the Python GIL under `ThreadPoolExecutor`.
- **Decision:** Keep one warm `ProcessPoolExecutor` across all ticks for stateless client batch proposals, committing ledger updates sequentially at the tick barrier via a single coordinator with `(run_id, tick, client_id, seq, side, ticker)` idempotency keys.
- **Trade-off:** Delivered `1.49x` speedup on 4 workers (`37.93s -> 25.51s` on Seed 42) prior to removing LangGraph; after removing LangGraph cut sequential runtime in half (`18.49s` vs `18.33s` at `workers=4`), per-tick IPC pickling and single-writer SQLite WAL commits dominate (`1.01x` at 50 accounts), motivating the 10× shared-memory roadmap.

## ADR-007: Pruning `LangGraph` to a Pure-Python Finite-State Machine
- **Context:** Our deterministic 5-node per-client routing never used LLM tool-calling, human interrupts, or distributed graph persistence, yet pulled 32 transitive packages into the production image.
- **Decision:** Replace `StateGraph` with `_execute_state_machine` in `src/agents/pipeline.py` and remove `langgraph` from `pyproject.toml`/`uv.lock`.
- **Trade-off:** Cut production runtime dependencies from 43+ to 11 pure Python/NumPy/Pandas/Pydantic packages (`0` vulnerabilities in `pip-audit`) and halved single-worker execution latency.

## ADR-008: Dropping Directional Momentum & Portfolio Vol-Targeting via Acceptance Gate
- **Context:** Correlated Student-t GARCH returns are unforecastable in mean by construction (Phase 1 proved all momentum IC 95% CIs straddle zero across 30 dev seeds), while EWMA volatility strongly forecasts future volatility (`+0.343` 5d RV, `p=7.97e-22`).
- **Decision:** Enforce an immutable dev-seed (`1..30`) Acceptance Gate before touching held-out seeds (`1000..1029`). Promoted Phase 2 cost-reduction mechanics (`0.289%/yr -> 0.033%/yr`) and Phase 3 unscaled `global_inv_vol` (`0.018%/yr` dev fee drag), while rejecting explicit `target_vol_mult` and `class_inv_vol` when neither improved paired net Sharpe or stress Sharpe over Suitability BH.

## ADR-006: Two Baselines & Transaction Cost Model
- **Context:** Active management without slippage/fees inflates Sharpe; single unconstrained baselines mislead across conservative vs. aggressive risk bands.
- **Decision:** Charge explicit asset `spread_bps + 1.0 bps` commission and compare against both an unconstrained Equal-Weight Buy-and-Hold and a per-risk-band Suitability-Adjusted Static Buy-and-Hold.
