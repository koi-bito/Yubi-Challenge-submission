# Autonomous Portfolio Management System (Yubi Problem Statement 5)

A deterministic, multi-agent portfolio management system orchestrating **Research → Drift Pre-Enrichment → Portfolio Construction → Fail-Closed Compliance Gate → Idempotent Execution** across **50 distinct client accounts** over a **504-trading-day (2-year) horizon** with zero compliance breaches or double-fills.

---

## Architecture & Execution Flow

1. **Research Agent (`src/agents/research.py`)**: Computes anti-lookahead cross-asset EWMA volatility, shrunk PSD-projected EWMA covariance matrices, and volatility-stress regime scaling once per tick on strictly past-and-current data (`<= tick`).
2. **Pre-Construction Drift Enricher (`src/compliance/engine.py`)**: Evaluates mark-to-market holdings at tick start (`detect_drift`), flagging any passive breach from market movement and injecting `RemediationConstraints` before Construction runs.
3. **Portfolio Construction Agent (`src/agents/optimizer.py`)**: Allocates via EWMA inverse-volatility weights projected onto each client's suitability polytope (`Dykstra` cyclic projection), using spread-scaled no-trade tolerance bands (`6%`), post-scaling minimum trade thresholds (`0.75%`), batch order netting, and on-demand `T0` T-bill cash sweeps, sizing quantized `Decimal` share batches inside daily turnover and settled-cash limits.
4. **Fail-Closed Compliance Gate (`src/agents/pipeline.py`)**: Validates the **atomic per-client tick batch** against declarative Tier 0 (solvency), Tier 1 (suitability), and Tier 2 (turnover) rules inside a deterministic typed Python finite-state pipeline (`_execute_state_machine`; 11 pinned production dependencies). Any unhandled exception halts execution (`FAIL_CLOSED_BLOCK`). Blocked batches retry up to `max_retries=2`, then route to a deterministic remediation/hold fallback.
5. **Single-Coordinator Ledger (`src/ledger/store.py`, `src/sim/runner.py`)**: A warm `ProcessPoolExecutor` computes stateless client proposals in parallel behind a tick barrier; a single coordinator commits fills to SQLite WAL (`audit_events`, `idempotency_keys`, `checkpoints`) using `(run_id, tick, client_id, seq, side, ticker)` idempotency keys and verifying exact `Decimal` ledger conservation (`NAV == settled_cash + pending_receivables + sum(qty * price)`).

---

## One-Command Execution

Runs the **full 50-account × 504-tick simulation** offline on the bundled dataset (`data/`), requiring **zero API keys and zero network calls**, completing in **~12–13s** inside the Linux Docker container (`--workers 4`; ~18s on the Windows 11 `spawn` host — well under the 3-minute limit). Exits `0` **only if** all runtime invariants hold (`ActiveBreaches == 0`, `UnresolvedDrift == 0`, `DoubleFills == 0`, `MaxConservationErr == 0`).

```bash
# Build & run offline simulation in Docker (`make run` depends on `build`)
make build
make run

# Run full test suite inside an isolated offline Linux test container (248 tests)
make test
```

Local run & quality gates without Docker:
```bash
uv sync --frozen
uv run yubi-pms
make lint        # uv run ruff check src tests scripts && uv run ruff format --check src tests scripts
make typecheck   # uv run mypy src tests scripts
make test-host   # uv run pytest -v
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

# Run full unit, invariant, stateful property, and adversarial suites + strict quality gates
# (identical to `make lint`, `make typecheck`, and `make test-host`)
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy src tests scripts
uv run pytest -v

# Or build & run all 248 tests inside the isolated Linux test container:
make test

# Reproduce empirical evaluation & verification suites (explicit seed scopes)
uv run python scripts/benchmark.py           # 5-seed runtime & latency benchmark only (42,101,202,303,404)
uv run python scripts/phase4_stats_suite.py  # 30 dev seeds (1..30) statistical suite & null tests
uv run python scripts/mutation_test.py       # 257 AST mutants across compliance & ledger
uv run python scripts/phase7_holdout_freeze.py  # 30 held-out seeds (1000..1029) headline check
```

---

## Sample Observed Output (`make run` — single default seed `data/sample_market.csv`, Linux Docker, `--network none`, `--workers 4`)

(Single default seed `data/sample_market.csv` only — not a multi-seed evaluation claim; see [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for 30-seed held-out and dev statistics. Financial and invariant figures below are deterministic; wall-clock timing varies slightly by VM/host load, e.g. `12.18s` warm vs `16.02s` clean-clone build.)

```text
=== Yubi Autonomous Portfolio Management System (Problem 5) ===
Run ID          : yubi-sim
Clients / Ticks : 50 accounts x 504 ticks
Wall Time       : 12.18s (2069.3 client-ticks/s)
Latency (ms)    : p50=0.176 | p95=0.381 | p99=0.472
System Perf     : Ret=7.31% | Sharpe=0.645 | Sortino=1.022 | MaxDD=-2.80% | Calmar=3.234
Suitability BH  : Ret=6.43% | Sharpe=0.497 | MaxDD=-3.16%
EqualWeight BH  : Ret=9.13% | Sharpe=0.707 | MaxDD=-5.17%
Compliance/Cost : VetoRate=0.00% (0/25200) | Remediations=17 | FeeDrag=0.048%
Invariants      : ActiveBreaches=0 | UnresolvedDrift=0 | DoubleFills=0 | MaxConservationErr=0 | PASS=True
Proj Residual   : MaxProjectionResidual=5.55112e-17
Audit Summary   : Audit summary: 25200 total events, 0 blocked proposals, 17 compliance remediations.
Artifacts       : /app/outputs/yubi-sim_summary.json | /app/outputs/yubi-sim.db
```
