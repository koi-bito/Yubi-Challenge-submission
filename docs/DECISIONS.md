# Architecture Decision Records (ADRs)

## ADR-001: Deterministic Multi-Agent Hot Loop with Optional Decoupled LLM Adapter
- **Context:** Managing 50 accounts × 504 ticks (25,200 decisions) inside an offline-safe, `< 3 min` Docker container with zero compliance breaches.
- **Decision:** Keep all four LangGraph nodes (`Research`, `Construction`, `ComplianceGate`, `Execution`) deterministic (`numpy`/`pandas` signals, constrained optimization, pure-function rules); isolate LLMs behind `--llm-mode off|ollama|api` (default `off`).
- **Trade-off:** Trades narrative per-tick LLM reasoning for `< 30s` deterministic execution, 0 API dependencies, and mathematically verifiable invariants.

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
- **Context:** CPU-bound per-client optimization and LangGraph traversal hit the Python GIL under `ThreadPoolExecutor`.
- **Decision:** Keep one warm `ProcessPoolExecutor` across all ticks for stateless client batch proposals, committing ledger updates sequentially at the tick barrier via a single coordinator with `(run_id, tick, client_id, seq, side, ticker)` idempotency keys.
- **Trade-off:** Achieves `1.49x` speedup on 4 workers cleanly without cross-process locking hazards; IPC pickling bounds scaling at higher core counts (addressed in 10x roadmap).

## ADR-006: Two Baselines & Transaction Cost Model
- **Context:** Active management without slippage/fees inflates Sharpe; single unconstrained baselines mislead across conservative vs. aggressive risk bands.
- **Decision:** Charge explicit asset `spread_bps + 1.0 bps` commission and compare against both an unconstrained Equal-Weight Buy-and-Hold and a per-risk-band Suitability-Adjusted Static Buy-and-Hold.
