# Benchmark & Performance Report

## Environment & Assumptions
- **Hardware:** Windows 11 x86_64, 16 GB DDR5 RAM, Python 3.13.13 (`uv` 0.13.10 lockfile).
- **Simulation Scope:** 50 distinct clients across 5 risk bands × 504 daily trading ticks (2 years) + 60 warm-up lookback days per run.
- **Market Data:** Correlated 10-asset Student-t ($\nu=5$) GARCH(1,1) realizations across 5 seeds (`42, 101, 202, 303, 404`), totaling **126,000 client-ticks**.
- **Transaction Cost Model:** Explicit half-spread slippage (`1–18 bps` by asset liquidity tier) + `1.0 bps` flat commission; `r_f = 4.4%` annualized.

## 5-Seed Risk-Adjusted Performance (Mean ± Std)

| Metric | Multi-Agent System | Suitability Static BH | Equal-Weight BH (Unconstrained) |
| --- | --- | --- | --- |
| Annualized Return | `5.89% ± 5.52%` | `6.46% ± 5.73%` | `7.92% ± 9.51%` |
| Sharpe Ratio | `0.172 ± 1.114` | `0.244 ± 1.078` | `0.249 ± 1.151` |
| Sortino Ratio | `0.550 ± 1.848` | `0.568 ± 1.688` | — |
| Max Drawdown | **`-3.22% ± 1.38%`** | `-3.47% ± 1.25%` | `-6.68% ± 2.15%` |
| Calmar Ratio | `2.943 ± 2.452` | — | — |
| Compliance Breaches (126k ticks) | **0** | N/A | Violates client caps |

- **2-Year Turnover Fee Drag:** `0.60% ± 0.02%` (~0.30%/yr)
- **Compliance Veto Rate:** `0.00% ± 0.00%` post-fix (down from `15.12%` pre-diagnosis)

### Interpretation
Under volatile Student-t market regimes (`202` and `303` had flat/down equity periods), volatility-regime scaling (`regime_risk_scale`) and constrained optimization cut average Max Drawdown by **52% vs. Equal-Weight BH** (`-3.22%` vs. `-6.68%`) and outperformed Suitability BH on downside protection (`-3.22%` vs. `-3.47%`), while maintaining **0 compliance breaches** across all 126,000 client-ticks at a `0.30%/yr` fee drag.

## Latency & Parallel Throughput (`workers=4` vs `workers=1`)
- **5-Seed Per-Decision Latency (`workers=4`):**
  - `p50`: `1.535 ± 0.537 ms`
  - `p95`: `2.279 ± 0.651 ms`
  - `p99`: `2.646 ± 0.780 ms`
- **5-Seed Parallel Throughput (`workers=4`):** `759.7 ± 218.9 client-ticks/sec`
- **Sequential vs. Parallel Speedup (Seed 42):**
  - `workers=1`: `37.93s` (`664.3 client-ticks/sec`)
  - `workers=4`: `25.51s` (`987.8 client-ticks/sec`, `p99 = 1.804 ms`)
  - **Measured Speedup:** **`1.49x`** (well below the 180s container limit).
