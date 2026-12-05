"""Phase 1 Diagnostic: Momentum IC, Vol Forecastability, and Paired CRN Baseline (Dev 1..30)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from xml.sax.saxutils import escape

from assets.loader import load_asset_universe
from clients.loader import load_clients
from compliance.loader import load_rules
from sim.evaluation import (
    DEV_SEEDS,
    ICBucketReport,
    ICDiagnosticReport,
    compute_ic_diagnostic,
    paired_report_to_dict,
    run_paired_seed_suite,
)


def _render_ic_svg(report: ICDiagnosticReport, out_path: Path) -> None:
    """Render a publication-grade two-panel SVG comparing Momentum IC vs Vol Forecast IC."""
    xs_map = {(b.label, b.horizon_days, b.metric): b for b in report.cross_sectional}
    asset_map = {(b.label, b.horizon_days, b.metric): b for b in report.per_asset_momentum}
    vol_map = {(b.label, b.horizon_days, b.metric): b for b in report.volatility_forecast}

    panel_a_items: list[tuple[str, ICBucketReport]] = [
        ("XS NonCash 1d (Rank)", xs_map[("noncash", 1, "spearman")]),
        ("XS NonCash 5d (Rank)", xs_map[("noncash", 5, "spearman")]),
        ("XS NonCash 20d (Rank)", xs_map[("noncash", 20, "spearman")]),
        ("XS All 5d (Rank)", xs_map[("all", 5, "spearman")]),
        ("SPY TS 5d (Pearson)", asset_map[("SPY", 5, "pearson")]),
        ("QQQ TS 5d (Pearson)", asset_map[("QQQ", 5, "pearson")]),
        ("HYG TS 5d (Pearson)", asset_map[("HYG", 5, "pearson")]),
        ("LQD TS 5d (Pearson)", asset_map[("LQD", 5, "pearson")]),
        ("VCIT TS 5d (Pearson)", asset_map[("VCIT", 5, "pearson")]),
        ("TLT TS 5d (Pearson)", asset_map[("TLT", 5, "pearson")]),
        ("IEF TS 5d (Pearson)", asset_map[("IEF", 5, "pearson")]),
        ("SHY TS 5d (Pearson)", asset_map[("SHY", 5, "pearson")]),
    ]

    panel_b_items: list[tuple[str, ICBucketReport]] = [
        ("TS |r_t+1| 1d (Pearson)", vol_map[("noncash_ts_abs_ret", 1, "pearson")]),
        ("TS Realized Vol 5d (Pearson)", vol_map[("noncash_ts_realized_vol", 5, "pearson")]),
        ("TS Realized Vol 20d (Pearson)", vol_map[("noncash_ts_realized_vol", 20, "pearson")]),
        ("XS Realized Vol 5d (Rank)", vol_map[("noncash_xs_realized_vol", 5, "spearman")]),
        ("XS Realized Vol 20d (Rank)", vol_map[("noncash_xs_realized_vol", 20, "spearman")]),
    ]

    width = 1180
    height = 700
    left_pad = 220
    right_pad = 330
    plot_w = width - left_pad - right_pad

    def _x_map(val: float, xmin: float, xmax: float) -> float:
        clamped = max(xmin, min(xmax, val))
        return left_pad + ((clamped - xmin) / (xmax - xmin)) * plot_w

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .title { font-size: 18px; font-weight: 700; }",
        "  .subtitle { font-size: 12px; fill: #475569; }",
        "  .sec { font-size: 14px; font-weight: 700; fill: #0f172a; }",
        "  .lbl { font-size: 12px; }",
        "  .val { font-size: 11px; fill: #334155; font-family: Consolas, monospace; }",
        "  .tick { font-size: 11px; fill: #64748b; }",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="28" y="34" class="title">'
        "Phase 1 Signal Diagnostic: Momentum IC vs. GARCH Volatility Forecastability"
        "</text>",
        '<text x="28" y="54" class="subtitle">'
        "30 Development Seeds (1..30) | Student-t (df=5) GARCH(1,1) | "
        "Mean and 95% Student-t CIs across seeds (held-out 1000..1029 untouched)"
        "</text>",
    ]

    def _draw_panel(
        title: str,
        items: list[tuple[str, ICBucketReport]],
        y_top: int,
        xmin: float,
        xmax: float,
        ticks: list[float],
        color_zero_in: str,
        color_sig: str,
    ) -> int:
        row_h = 28
        panel_h = len(items) * row_h + 24
        lines.append(f'<text x="28" y="{y_top}" class="sec">{escape(title)}</text>')
        chart_top = y_top + 14
        chart_bot = chart_top + len(items) * row_h

        lines.append(
            f'<rect x="{left_pad}" y="{chart_top}" width="{plot_w}" '
            f'height="{len(items) * row_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
        )

        # Grid & zero line
        for tk in ticks:
            tx = _x_map(tk, xmin, xmax)
            is_zero = abs(tk) < 1e-9
            stroke = "#0f172a" if is_zero else "#e2e8f0"
            sw = "1.5" if is_zero else "1"
            dash = ' stroke-dasharray="4,3"' if is_zero else ""
            lines.append(
                f'<line x1="{tx:.1f}" y1="{chart_top}" x2="{tx:.1f}" y2="{chart_bot}" '
                f'stroke="{stroke}" stroke-width="{sw}"{dash}/>'
            )
            lines.append(
                f'<text x="{tx:.1f}" y="{chart_bot + 16}" text-anchor="middle" '
                f'class="tick">{tk:+.2f}</text>'
            )

        for idx, (lbl, bucket) in enumerate(items):
            s = bucket.summary
            cy = chart_top + idx * row_h + row_h * 0.5
            x_lo = _x_map(s.ci_95_low, xmin, xmax)
            x_hi = _x_map(s.ci_95_high, xmin, xmax)
            x_mu = _x_map(s.mean, xmin, xmax)
            col = color_zero_in if s.contains_zero else color_sig

            lines.append(
                f'<text x="{left_pad - 10}" y="{cy + 4:.1f}" text-anchor="end" '
                f'class="lbl">{escape(lbl)}</text>'
            )
            lines.append(
                f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" '
                f'stroke="{col}" stroke-width="2.5"/>'
            )
            lines.append(
                f'<line x1="{x_lo:.1f}" y1="{cy - 5:.1f}" x2="{x_lo:.1f}" y2="{cy + 5:.1f}" '
                f'stroke="{col}" stroke-width="2"/>'
            )
            lines.append(
                f'<line x1="{x_hi:.1f}" y1="{cy - 5:.1f}" x2="{x_hi:.1f}" y2="{cy + 5:.1f}" '
                f'stroke="{col}" stroke-width="2"/>'
            )
            lines.append(f'<circle cx="{x_mu:.1f}" cy="{cy:.1f}" r="4.5" fill="{col}"/>')

            stat_txt = f"{s.mean:+.4f} [{s.ci_95_low:+.4f}, {s.ci_95_high:+.4f}] p={s.p_value:.3f}"
            lines.append(
                f'<text x="{left_pad + plot_w + 10}" y="{cy + 4:.1f}" '
                f'class="val">{escape(stat_txt)}</text>'
            )
        return y_top + panel_h + 24

    next_y = _draw_panel(
        title="A. Momentum Signal IC vs. Forward Returns (All 95% CIs straddle 0 -> Noise)",
        items=panel_a_items,
        y_top=88,
        xmin=-0.10,
        xmax=0.10,
        ticks=[-0.10, -0.05, 0.0, 0.05, 0.10],
        color_zero_in="#dc2626",
        color_sig="#2563eb",
    )
    _draw_panel(
        title="B. EWMA Volatility Forecast IC vs. Forward Realized Volatility (Genuine Edge)",
        items=panel_b_items,
        y_top=next_y + 18,
        xmin=-0.10,
        xmax=1.00,
        ticks=[0.0, 0.25, 0.50, 0.75, 1.00],
        color_zero_in="#dc2626",
        color_sig="#059669",
    )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run Phase 1 IC diagnostic and 30-seed CRN baseline pairing on DEV_SEEDS (1..30)."""
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "outputs" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = load_asset_universe(data_dir / "sample_assets.yaml")
    rules = load_rules(data_dir / "sample_rules.yaml")
    clients = load_clients(data_dir / "sample_clients.json")

    t0 = time.perf_counter()
    print(f"Running Phase 1 IC diagnostic on {len(DEV_SEEDS)} dev seeds (1..30)...")
    ic_report = compute_ic_diagnostic(assets=assets, seeds=DEV_SEEDS, horizons=(1, 5, 20))
    ic_elapsed = time.perf_counter() - t0
    print(f"IC diagnostic completed in {ic_elapsed:.2f}s.\n")

    ic_json_path = out_dir / "phase1_ic_diagnostic.json"
    ic_json_path.write_text(ic_report.model_dump_json(indent=2), encoding="utf-8")
    svg_path = out_dir / "phase1_ic_plot.svg"
    _render_ic_svg(ic_report, svg_path)

    print("=== Cross-Sectional Momentum IC (30 Dev Seeds) ===")
    for b in ic_report.cross_sectional:
        s = b.summary
        print(
            f"  {b.label:8s} h={b.horizon_days:2d}d {b.metric:8s}: "
            f"mean={s.mean:+.4f}, 95% t-CI=[{s.ci_95_low:+.4f}, {s.ci_95_high:+.4f}], "
            f"boot=[{b.bootstrap_95_low:+.4f}, {b.bootstrap_95_high:+.4f}], "
            f"p={s.p_value:.4f}, contains_zero={s.contains_zero}"
        )

    print("\n=== Per-Asset 5d Momentum Time-Series IC (30 Dev Seeds) ===")
    for b in ic_report.per_asset_momentum:
        if b.horizon_days == 5 and b.metric == "pearson":
            s = b.summary
            print(
                f"  {b.label:5s} h=5d pearson: mean={s.mean:+.4f}, "
                f"95% CI=[{s.ci_95_low:+.4f}, {s.ci_95_high:+.4f}], "
                f"p={s.p_value:.4f}, contains_zero={s.contains_zero}"
            )

    print("\n=== EWMA Volatility Forecast IC vs. Forward Realized Vol (30 Dev Seeds) ===")
    for b in ic_report.volatility_forecast:
        s = b.summary
        print(
            f"  {b.label:25s} h={b.horizon_days:2d}d {b.metric:8s}: "
            f"mean={s.mean:+.4f}, 95% CI=[{s.ci_95_low:+.4f}, {s.ci_95_high:+.4f}], "
            f"p={s.p_value:.2e}, contains_zero={s.contains_zero}"
        )

    print(f"\nRunning Phase 1 Paired-CRN Suite across {len(DEV_SEEDS)} dev seeds (1..30)...")
    t1 = time.perf_counter()
    records, paired = run_paired_seed_suite(
        assets=assets,
        clients=clients,
        rules=rules,
        seeds=DEV_SEEDS,
        regime="normal",
        max_workers=12,
    )
    pair_elapsed = time.perf_counter() - t1
    print(f"Paired 30-seed evaluation completed in {pair_elapsed:.2f}s.\n")

    paired_path = out_dir / "phase1_paired_baseline.json"
    paired_path.write_text(
        json.dumps(paired_report_to_dict(records, paired), indent=2),
        encoding="utf-8",
    )

    print("=== Phase 1 Paired CRN Baseline Summary (Dev Seeds 1..30) ===")
    print(
        f"  System Return      : {paired.system_return.mean:.2%} +/- {paired.system_return.std:.2%}"
    )
    print(
        f"  Suitability BH Ret : {paired.suitability_return.mean:.2%} +/- "
        f"{paired.suitability_return.std:.2%}"
    )
    print(
        f"  Paired Delta Ret   : {paired.delta_return.mean:+.3%} "
        f"[{paired.delta_return.ci_95_low:+.3%}, {paired.delta_return.ci_95_high:+.3%}] "
        f"(t={paired.delta_return.t_stat:.2f}, p={paired.delta_return.p_value:.4f})"
    )
    print(
        f"  System Sharpe      : {paired.system_sharpe.mean:.3f} +/- {paired.system_sharpe.std:.3f}"
    )
    print(
        f"  Suitability Sharpe : {paired.suitability_sharpe.mean:.3f} +/- "
        f"{paired.suitability_sharpe.std:.3f}"
    )
    print(
        f"  Paired Delta Sharpe: {paired.delta_sharpe.mean:+.4f} "
        f"[{paired.delta_sharpe.ci_95_low:+.4f}, {paired.delta_sharpe.ci_95_high:+.4f}] "
        f"(t={paired.delta_sharpe.t_stat:.2f}, p={paired.delta_sharpe.p_value:.4f})"
    )
    print(
        f"  Agg-Book dSharpe   : {paired.delta_agg_sharpe.mean:+.4f} "
        f"[{paired.delta_agg_sharpe.ci_95_low:+.4f}, {paired.delta_agg_sharpe.ci_95_high:+.4f}] "
        f"(t={paired.delta_agg_sharpe.t_stat:.2f}, p={paired.delta_agg_sharpe.p_value:.4f})"
    )
    print(
        f"  Paired Delta MaxDD : {paired.delta_maxdd.mean:+.3%} "
        f"[{paired.delta_maxdd.ci_95_low:+.3%}, {paired.delta_maxdd.ci_95_high:+.3%}]"
    )
    print(
        f"  Fee Drag (2yr/ann) : {paired.fee_drag_2yr_pct.mean:.3f}% / "
        f"{paired.fee_drag_ann_pct.mean:.3f}%/yr "
        f"(tick-0 transition={paired.tick0_transition_fee_pct.mean:.3f}%)"
    )
    print(
        f"  Veto / Remediation : Veto={paired.veto_rate.mean:.4%}, "
        f"Remediations/seed={paired.remediation_events.mean:.1f}"
    )
    print(
        f"  Invariants Zero    : {paired.all_invariants_zero} "
        f"(active={paired.total_active_breaches}, unres={paired.total_unresolved_breaches}, "
        f"double={paired.total_double_fills}, max_cons={paired.max_conservation_error})"
    )
    print("\n=== Per-Band Paired Delta Sharpe (System - Suitability BH) ===")
    for band_name, ds in paired.band_delta_sharpe.items():
        dr = paired.band_delta_return[band_name]
        print(
            f"  {band_name:20s}: dSharpe={ds.mean:+.4f} (p={ds.p_value:.4f}) | "
            f"dRet={dr.mean:+.3%} (p={dr.p_value:.4f})"
        )
    print(f"\nArtifacts written to: {ic_json_path}, {svg_path}, {paired_path}")


if __name__ == "__main__":
    main()
