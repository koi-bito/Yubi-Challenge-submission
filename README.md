# Autonomous Portfolio Management System (Yubi Problem Statement 5)

A deterministic, multi-agent portfolio management system orchestrating **Research → Drift Pre-Enrichment → Portfolio Construction → Fail-Closed Compliance Gate → Idempotent Execution** across **50 distinct client accounts** over a **504-trading-day (2-year) horizon** with zero compliance breaches or double-fills.

---

## Architecture & Execution Flow

1. **Research Agent (`src/agents/research.py`)**: Computes anti-lookahead cross-asset EWMA volatility, 15d/60d momentum, and volatility-stress regime scaling once per tick on strictly past-and-current data (`<= tick`).
2. **Pre-Construction Drift Enricher (`src/compliance/engine.py`)**: Evaluates mark-to-market holdings at tick start (`detect_drift`), flagging any passive breach from market movement and injecting `RemediationConstraints` before Construction runs.
3. **Portfolio Construction Agent (`src/agents/optimizer.py`)**: Solves a constrained risk-budgeted target-weight projection onto each client's suitability polytope (`Dykstra` cyclic projection), sizing quantized `Decimal` share batches inside daily turnover and settled-cash limits.
4. **Fail-Closed Compliance Gate (`src/agents/pipeline.py`)**: Validates the **atomic per-client tick batch** against declarative Tier 0 (solvency), Tier 1 (suitability), and Tier 2 (turnover) rules inside a LangGraph `StateGraph`. Any unhandled exception halts execution (`FAIL_CLOSED_BLOCK`). Blocked batches retry up to `max_retries=2`, then route to a deterministic remediation/hold fallback.
5. **Single-Coordinator Ledger (`src/ledger/store.py`, `src/sim/runner.py`)**: A warm `ProcessPoolExecutor` computes stateless client proposals in parallel behind a tick barrier; a single coordinator commits fills to SQLite WAL (`audit_events`, `idempotency_keys`, `checkpoints`) using `(run_id, tick, client_id, seq, side, ticker)` idempotency keys and verifying exact `Decimal` ledger conservation (`NAV == settled_cash + pending_receivables + sum(qty * price)`).

---

## One-Command Execution

Runs the **full 50-account × 504-tick simulation** offline on the bundled dataset (`data/`), requiring **zero API keys and zero network calls**, completing in **~20s** in Docker (well under the 3-minute limit). Exits `0` **only if** all runtime invariants hold (`ActiveBreaches == 0`, `UnresolvedDrift == 0`, `DoubleFills == 0`, `MaxConservationErr == 0`).

```bash
docker build -t yubi-pms:submission .
docker run --rm yubi-pms:submission
```

Local run without Docker:
```bash
uv sync --frozen
uv run yubi-pms
```

---

## Runtime Override Flags & Environment Variables

Inject out-of-sample market data, unseen asset universes, custom client books, or new risk bands without modifying code:

| CLI Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--market-data PATH` | `YUBI_MARKET_DATA` | `data/sample_market.csv` | Market price CSV (wide or tidy) |
| `--assets PATH` | `YUBI_ASSETS` | `data/sample_assets.yaml` | Asset universe YAML/JSON |
| `--clients PATH` | `YUBI_CLIENTS` | `data/sample_clients.json` | Client suitability profiles JSON/YAML |
| `--rules PATH` | `YUBI_RULES` | `data/sample_rules.yaml` | Declarative risk-band rules YAML/JSON |
| `--llm-mode {off,ollama,api}` | `YUBI_LLM_MODE` | `off` | Optional decoupled audit/IPS adapter |
| `--workers INT` | `YUBI_WORKERS` | `4` | Parallel worker pool size (`1` = sequential) |
| `--warmup-ticks INT` | — | `60` (auto-scaled if `<505` rows) | Lookback rows before tick `0` |
| `--resume` / `--checkpoint-every INT` | — | `False` / `25` | Resume from last SQLite checkpoint |
| `--output-dir PATH` | `YUBI_OUTPUT_DIR` | `outputs` | Artifact directory (`summary.json`, `.db`, `.jsonl`) |

Optional LLM mode (`--llm-mode api`) reads `LLM_API_KEY`, `LLM_API_URL`, and `LLM_MODEL` from the environment (`--llm-mode off` requires none).

### Override Input Schemas
- **Market CSV (`--market-data`)**: Wide format `date,SHV,SGOV,...,SPY` (`YYYY-MM-DD`, numeric prices; empty/`<=0` treated as halted) **or** tidy format `date,ticker,close`.
- **Assets YAML/JSON (`--assets`)**: Top-level `assets` list with `ticker`, `name`, `asset_class` (`equity|sovereign_bond|ig_credit|hy_credit|tbill_cash`), `duration_years`, `credit_rating` (`AAA..B|NR`), `liquidity_tier` (`T0..T3`), `settlement_days`, `spread_bps`, `base_volatility`.
- **Clients JSON/YAML (`--clients`)**: Top-level `clients` list with `client_id`, `name`, `risk_band` (dynamic string matching a key in `--rules`), `horizon_years`, `liquidity_need_pct`, `max_settlement_days`, `initial_cash`, `initial_holdings`.
- **Rules YAML/JSON (`--rules`)**: `version`, `settled_cash_policy`, `max_daily_turnover_pct`, `commission_bps`, `min_trade_notional`, `remediation_buffer`, and `risk_bands` mapping each band name to suitability bounds.

---

## Live Audit Query & Test Commands

```bash
# Query blocked or executed trades from persisted SQLite audit log
uv run python -m sim.audit_cli --db outputs/yubi-sim.db --verdict BLOCK --limit 20

# Run full unit, invariant, and adversarial test suites + strict quality gates
uv run ruff check src tests scripts
uv run mypy src tests scripts
uv run pytest -v

# Reproduce 5-seed benchmark suite
uv run python scripts/benchmark.py
```

---

## Sample Observed Output (`docker run --rm --network none yubi-pms:submission`)

```text
=== Yubi Autonomous Portfolio Management System (Problem 5) ===
Run ID          : yubi-sim
Clients / Ticks : 50 accounts x 504 ticks
Wall Time       : 19.50s (1292.3 client-ticks/s)
Latency (ms)    : p50=1.074 | p95=1.653 | p99=1.932
System Perf     : Ret=6.08% | Sharpe=0.428 | Sortino=0.665 | MaxDD=-2.48% | Calmar=3.047
Suitability BH  : Ret=6.43% | Sharpe=0.497 | MaxDD=-3.16%
EqualWeight BH  : Ret=9.13% | Sharpe=0.707 | MaxDD=-5.17%
Compliance/Cost : VetoRate=0.00% (0/25200) | Remediations=112 | FeeDrag=0.615%
Invariants      : ActiveBreaches=0 | UnresolvedDrift=0 | DoubleFills=0 | MaxConservationErr=0 | PASS=True
Audit Summary   : Audit summary: 25200 total events, 0 blocked proposals, 112 compliance remediations.
Artifacts       : /app/outputs/yubi-sim_summary.json | /app/outputs/yubi-sim.db
```
