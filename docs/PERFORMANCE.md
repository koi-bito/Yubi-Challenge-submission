# Benchmark & Performance Report

Every number below is explicitly labelled with its exact dataset, seed range, and transaction cost scope.

## Environment & Assumptions
- **Hardware:** Windows 11 x86_64, 16 GB DDR5 RAM, Python 3.13.13 (`uv` 0.13.10 lockfile, 11 pinned runtime packages).
- **Simulation Scope:** 50 distinct clients across 5 risk bands × 504 daily trading ticks (2 years) + 60 warm-up lookback days per run (`25,200` client-ticks per seed).
- **Transaction Cost Model:** Explicit half-spread slippage (`1–18 bps` by asset liquidity tier) + `1.0 bps` flat commission; `r_f = 4.4%` annualized. `Suitability Static BH` and `Equal-Weight BH` incur zero ongoing turnover fees.

---

## 1. Headline Out-of-Sample Result — 30 Held-Out Seeds (`1000..1029`, 756,000 Client-Ticks)

Evaluated **once after full configuration freeze** (`outputs/diagnostics/phase7_holdout_report.json`):

| Metric | Frozen System | Suitability Static BH | Equal-Weight BH (Unconstrained) |
| --- | --- | --- | --- |
| Annualized Return | `5.87% ± 2.78%` | `5.63% ± 2.60%` | `6.76% ± 4.50%` |
| Client-Mean Sharpe Ratio | `0.342 ± 0.748` | `0.277 ± 0.687` | `0.350 ± 0.721` |
| Client-Mean Sortino Ratio | `0.562 ± 1.133` | `0.455 ± 1.029` | — |
| Max Drawdown | **`-3.34% ± 1.18%`** | `-3.42% ± 1.25%` | `-6.39% ± 2.57%` |
| Calmar Ratio | `3.084 ± 1.759` | — | — |
| Compliance Breaches / Double-Fills | **0 / 0** | Unmonitored passive drift | Violates client caps |

- **Fee Drag (`1000..1029`):** `0.038% ± 0.006%` (2-year) / **`0.019% ± 0.003%/yr`** | **Compliance Veto Rate:** `0.000%` | **Mean Remediations:** `10.0 / run`.
- **Paired Inference vs. Suitability BH (`1000..1029`):** Paired client-mean `ΔReturn = +0.239% (p=0.148)`, `ΔSharpe = +0.065 (p=0.085)`; pooled `15,090`-day `Jobson-Korkie-Memmel ΔSharpe = +0.066 (p=0.133)`, `Ledoit-Wolf HAC p=0.134`, `Ledoit-Wolf Studentized Bootstrap (B=2000) p=0.119`, `Politis-Romano Stationary Bootstrap ΔAggSharpe = +0.078 [-0.007, +0.156]`.
- **Paired Improvement vs. Phase 1 Momentum (`1000..1029`):** Improved Sharpe from `0.181` to `0.342` (`JK-Memmel ΔSharpe = +0.187, z = 4.106, p = 4.02e-5`; `Ledoit-Wolf Bootstrap p = 0.0005`; `Stationary Bootstrap ΔReturn = +0.739% [+0.425%, +1.081%]`).
- **Deflated Sharpe Ratio (`N=15` dev trials, `kurt=11.50`):** `Absolute System DSR = 0.9907`; `Active PSR vs. Phase 1 = 0.9999`.

---

## 2. Development & Statistical Protocol — 30 Dev Seeds (`1..30`, 756,000 Client-Ticks)

### Optimization Trajectory Under Acceptance Gate (`outputs/experiments/trial_log.json`)
1. **Phase 1 Momentum Baseline:** `Ret = 5.66% ± 2.33%`, `Sharpe = 0.330 ± 0.634`, `MaxDD = -3.09%`, `Fee = 0.289%/yr`, `ΔSharpe vs SuitBH = -0.077 (p=0.0023)`.
   - **Momentum IC Proof (`phase1_ic_diagnostic.json`):** Cross-sectional non-cash `1d/5d/20d` Spearman IC `= +0.0010 (p=0.764)`, `+0.0098 (p=0.216)`, `-0.0032 (p=0.792)` — all 12 cross-sectional and all 10 per-asset 95% CIs straddle zero, whereas EWMA vol predicts realized volatility (`+0.343` 5d RV, `p=7.97e-22`).
2. **Phase 2 Cost Reduction (`p2_sweep_band6_edge25_net`):** Added `6%` spread-scaled deadband, `0.75%` min-trade threshold, `25%` rebalance-to-edge, batch netting, and on-demand `T0` cash sweep -> `Ret = 6.04%`, `Sharpe = 0.407`, `Fee = 0.033%/yr` (`-88.6%`), `ΔSharpe vs P1 = +0.076 (p=0.0126)`.
3. **Phase 3 Momentum Removal (`p3_global_invvol_novt` — Frozen Default):** Removed momentum noise in favor of pure EWMA inverse-vol (`global_inv_vol`) -> `Ret = 6.08% ± 2.28%`, `Sharpe = 0.412 ± 0.600`, `MaxDD = -3.22% ± 1.34%`, `Fee = 0.018%/yr`, `ΔSharpe vs SuitBH = +0.005 (JK-Memmel p=0.943, LW-Boot p=0.937)`, `JK-Memmel ΔSharpe vs P1 = +0.093 (p=0.046)`, `LW-Boot p=0.043`, `Absolute DSR (N=15) = 0.9969`. Portfolio-level `target_vol_mult` and `class_inv_vol` were rejected by the Acceptance Gate.

### Null & Transaction Cost Sensitivity (`outputs/diagnostics/phase4_stats_report.json`, 30 Dev Seeds)
- **Null Test — Time-Permuted Returns:** `SysRet = 6.03%` vs `SuitBH 5.97%`, `SysSharpe = 0.405`, `Fee = 0.017%/yr`, `0` breaches.
- **Null Test — Zero-Drift Permuted (`r_f = 4.4%`):** `SysRet = 4.61%` vs `SuitBH 4.46%`, `SysSharpe = 0.029`, `Fee = 0.016%/yr`, `0` breaches (confirms zero spurious overfit alpha).
- **Flat Cost Sensitivity (`2.5 / 5.0 / 10.0 bps`):** `SysRet = 6.01% / 5.99% / 5.95%`, `SysSharpe = 0.413 / 0.408 / 0.398`, `ΔSharpe vs SuitBH = +0.0064 / +0.0014 / -0.0095`, `Fee = 0.021% / 0.042% / 0.083%/yr` (remains below `0.10%/yr` even at `10 bps`), `0` breaches.

---

## 3. Runtime & Parallel Scaling Benchmark Only — Not a Performance Claim

> **Scope note:** Financial performance metrics are reported strictly on the 30-seed held-out (`1000..1029`) and 30-seed dev (`1..30`) suites above. The 5-seed suite (`42, 101, 202, 303, 404`, `126,000` client-ticks, `0` breaches, `0.00%` vetoes) below profiles runtime, latency, and worker scaling only (`outputs/benchmarks/benchmark_5seeds.json`).

### Host Profiling — Windows 11 (`Python 3.13.13`, `ProcessPoolExecutor` spawn)
- **5-Seed Per-Decision Latency (`workers=4`):** `p50 = 0.194 ± 0.002 ms` | `p95 = 0.413 ± 0.004 ms` | `p99 = 0.515 ± 0.007 ms`.
- **5-Seed Parallel Throughput (`workers=4`):** `1383.7 ± 18.3 client-ticks/sec`.
- **Sequential vs. Parallel Wall Time (Seed 42, Windows 11 host):** `workers=1` finished in `18.49s` (`1363.1 client-ticks/s`, halved from `37.93s` prior to LangGraph removal) vs. `workers=4` at `18.33s` (`1.01x` speedup — bounded at 50 accounts by fixed tick-barrier IPC pickling and single-writer SQLite WAL commits).

### Container Profiling — Linux Docker (`python:3.13.3-slim-bookworm` VM, `fork`, `--network none`)
- **Default Dataset (`data/sample_market.csv`, `workers=4`):** Runs in `~12–13s` (`>1,950 client-ticks/sec`; exact single-run telemetry in [README.md](../README.md) and [TESTING.md](TESTING.md)) — faster than the Windows host primarily because Linux `fork` avoids Windows process-spawn overhead.
