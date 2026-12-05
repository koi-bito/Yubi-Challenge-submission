# System Architecture

## Overview
A deterministic four-agent portfolio management system orchestrated via a pure-Python typed finite-state pipeline (`_execute_state_machine` in `src/agents/pipeline.py`) that manages 50 diverse client accounts across a 10-asset multi-class universe over a 504-trading-day (2-year) horizon.

```
Tick t Start
   │
   ├─► PortfolioLedger.advance_settlements(t)      [Settled cash + T+N receivables]
   ├─► ResearchAgent.compute_market_signals(<= t)  [Anti-lookahead EWMA vol, shrunk cov, stress regime]
   │
   ▼  Tick-Barrier Parallel Dispatch (Warm ProcessPoolExecutor over 50 client shards)
┌────────────────────────────────────────────────────────────────────────────┐
│  Per-Client Deterministic State Machine                                    │
│                                                                            │
│  [drift_enrich] ──► [construction] ◄─────── (retry <= max_retries) ───────┐│
│                          │                                                ││
│                          ▼                                                ││
│                   [compliance_gate] (Fail-Closed try/except + Tier 0/1/2) ││
│                     ├── ALLOW ─────────────────► [execution_prepare]      ││
│                     ├── EXCEPTION ─────────────► [fail_closed_halt] (HOLD)││
│                     └── BLOCK (retries spent) ─► [fallback_remediation] ──┘│
└────────────────────────────────────────────────────────────────────────────┘
   │
   ▼  Single-Coordinator Tick Barrier
PortfolioLedger.execute_batch()
   ├── Defense-in-depth batch re-validation
   ├── Idempotency key deduplication: "{run_id}:{tick}:{client_id}:{seq}:{side}:{ticker}"
   ├── Exact Decimal double-entry accounting & conservation check
   └── Atomic SQLite WAL persistence (audit_events, idempotency_keys, checkpoints)
```

## Components
- **`src/assets/`**: Immutable Pydantic asset metadata (`equity`, `sovereign_bond`, `ig_credit`, `hy_credit`, `tbill_cash`) carrying `duration_years`, `credit_rating`, `liquidity_tier` (`T0`–`T3`), `settlement_days`, and `spread_bps`.
- **`src/clients/`**: Dynamic `ClientProfile` (`risk_band` intentionally an open `str` so unseen bands load via `--rules`) and immutable `AccountState` tracking `settled_cash`, `pending_receivables`, `cost_basis`, and `realized_pnl`.
- **`src/compliance/`**: Pure-function rule engine (`detect_drift`, `validate_batch`) driven by YAML/JSON config (`RuleSet`) with Tier 0/1/2 hierarchy, atomic batch projection, and breach-reducing sell allowance.
- **`src/market/`**: Wide/tidy CSV loader handling `NaN`/zero-price halts and duplicate dates, anti-lookahead `SimulationClock`, and correlated Student-t GARCH(1,1) synthetic scenario generator.
- **`src/agents/`**: Cross-sectional `ResearchAgent` (EWMA vol & shrunk covariance, zero momentum tilt), constrained inverse-vol Dykstra simplex projection optimizer (`optimizer.py`) with spread-scaled tolerance bands, min-trade thresholds, cash sweeps, and batch netting, deterministic finite-state pipeline (`pipeline.py`), and optional off-by-default `llm_adapter.py`.
- **`src/ledger/`**: Single-writer `PortfolioLedger` backed by SQLite WAL (`audit_events`, `idempotency_keys`, `checkpoints`) and JSONL audit log.
- **`src/sim/`**: Tick-barrier coordinator (`runner.py`), benchmark metrics & baseline simulator (`metrics.py`), simulation CLI (`cli.py`), and live audit inspector (`audit_cli.py`).

## Known Failure Modes & Mitigations
1. **Halted/missing price during drift breach**: `R03_ZERO_PRICE_HALT_GUARD` forbids trading halted tickers; `detect_drift` distinguishes `has_remediable_breach` so non-halted assets absorb remediation and halted positions fall back to `last_known_prices` for MTM without deadlocking.
2. **Compliance engine runtime exception**: Caught inside `_compliance_gate_node`, routing straight to `_fail_closed_halt_node` (zero trades executed, `FAIL_CLOSED_BLOCK` logged).
3. **Mid-run process crash**: `load_checkpoint()` restores `states` at `last_completed_tick`, keeps `idempotency_keys` for `tick <= last_completed_tick` (preventing double-fills), and rolls back partial `tick > last_completed_tick` audit rows for clean replay.
