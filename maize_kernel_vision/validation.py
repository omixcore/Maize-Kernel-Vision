"""Manual Caliper Validation & Bland-Altman / ICC(2,1) Evaluation Module for Maize Kernel Vision 0.0.1.

Computes publication-standard agreement metrics between automated software measurements and
manual digital-caliper (or manual contour) ground truth:
- Linear R^2, Identity R^2, Pearson r
- MAE, RMSE, MAPE (%)
- Bland-Altman Mean Bias, SD of Differences, 95% Limits of Agreement (LoA), proportional bias p-value
- ICC(2,1) (two-way random-effects, single-measure, absolute agreement) + Lin's CCC
- 300 DPI PNG + vector SVG combined Regression & Bland-Altman publication figure
- Ready-to-fill caliper recording template generator (--create-template)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def compute_icc_2_1(y_manual: np.ndarray, y_auto: np.ndarray) -> float:
    """Compute ICC(2,1): two-way random-effects, single-measure, absolute agreement (McGraw & Wong, 1996)."""
    X = np.column_stack([y_manual, y_auto]).astype(np.float64)
    n, k = X.shape
    if n < 3:
        return float("nan")
    grand_mean = np.mean(X)
    row_means = np.mean(X, axis=1)
    col_means = np.mean(X, axis=0)

    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_total = np.sum((X - grand_mean) ** 2)
    ss_err = ss_total - ss_rows - ss_cols

    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))

    denom = ms_r + (k - 1) * ms_e + (k * (ms_c - ms_e)) / n
    if abs(denom) < 1e-12:
        return float("nan")
    return float((ms_r - ms_e) / denom)


def compute_lins_ccc(y_manual: np.ndarray, y_auto: np.ndarray) -> float:
    """Compute Lin's Concordance Correlation Coefficient (CCC)."""
    if len(y_manual) < 3:
        return float("nan")
    m1, m2 = float(np.mean(y_manual)), float(np.mean(y_auto))
    v1, v2 = float(np.var(y_manual, ddof=1)), float(np.var(y_auto, ddof=1))
    cov = float(np.cov(y_manual, y_auto, ddof=1)[0, 1])
    denom = v1 + v2 + (m1 - m2) ** 2
    return float((2.0 * cov) / denom) if abs(denom) > 1e-12 else float("nan")


def evaluate_trait_agreement(
    y_manual: np.ndarray,
    y_auto: np.ndarray,
    trait_name: str,
    unit: str = "mm",
) -> Dict[str, object]:
    """Compute full agreement & error statistics for a single trait."""
    mask = np.isfinite(y_manual) & np.isfinite(y_auto)
    ym = np.asarray(y_manual[mask], dtype=np.float64)
    ya = np.asarray(y_auto[mask], dtype=np.float64)
    n = len(ym)
    if n < 3:
        raise ValueError(f"Need at least 3 paired observations for {trait_name}, got {n}.")

    diff = ya - ym
    avg = 0.5 * (ya + ym)
    abs_err = np.abs(diff)

    slope, intercept, r_val, _, _ = stats.linregress(ym, ya)
    r2_linear = r_val ** 2
    ss_res = float(np.sum((ya - ym) ** 2))
    ss_tot = float(np.sum((ym - np.mean(ym)) ** 2))
    r2_identity = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mape = float(np.mean(abs_err / np.maximum(np.abs(ym), 1e-9)) * 100.0)

    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    loa_upper = bias + 1.96 * sd_diff
    loa_lower = bias - 1.96 * sd_diff
    _, _, _, prop_bias_p, _ = stats.linregress(avg, diff)

    icc = compute_icc_2_1(ym, ya)
    ccc = compute_lins_ccc(ym, ya)

    return {
        "Trait": trait_name,
        "Unit": unit,
        "N": n,
        "Pearson_r": round(float(r_val), 4),
        "R2_Linear": round(float(r2_linear), 4),
        "R2_Identity": round(float(r2_identity), 4),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE_pct": round(mape, 2),
        "Bias_Mean": round(bias, 4),
        "Bias_SD": round(sd_diff, 4),
        "LoA_Lower_95": round(loa_lower, 4),
        "LoA_Upper_95": round(loa_upper, 4),
        "Prop_Bias_p": round(float(prop_bias_p), 4),
        "ICC_2_1": round(icc, 4),
        "Lins_CCC": round(ccc, 4),
        "Slope": round(float(slope), 4),
        "Intercept": round(float(intercept), 4),
    }


def _collapse_replicates(df: pd.DataFrame, base_col: str) -> pd.Series:
    """Support either a single manual column (e.g., manual_length_mm) or replicate columns (_rep1..3)."""
    if base_col in df.columns:
        return pd.to_numeric(df[base_col], errors="coerce")
    stem = base_col.replace("_mm2", "").replace("_mm", "")
    rep_cols = [c for c in df.columns if c.startswith(stem + "_rep")]
    if rep_cols:
        return df[rep_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    raise KeyError(f"Missing column '{base_col}' (or replicate columns '{stem}_rep*').")


def create_caliper_template(auto_csv_or_xlsx: str | Path, out_xlsx: str | Path) -> str:
    """Create a ready-to-fill Excel recording sheet for 3x digital caliper replicates per kernel."""
    p = Path(auto_csv_or_xlsx)
    df_auto = pd.read_excel(p) if p.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(p)
    id_col = "kernel_id" if "kernel_id" in df_auto.columns else df_auto.columns[0]
    tpl = pd.DataFrame({
        "kernel_id": df_auto[id_col],
        "accession": df_auto["accession"] if "accession" in df_auto.columns else "",
        "auto_length_mm": df_auto["length_mm"] if "length_mm" in df_auto.columns else np.nan,
        "auto_width_mm": df_auto["width_min_feret_mm"] if "width_min_feret_mm" in df_auto.columns else np.nan,
        "auto_area_mm2": df_auto["area_mm2"] if "area_mm2" in df_auto.columns else np.nan,
        "manual_length_rep1": "",
        "manual_length_rep2": "",
        "manual_length_rep3": "",
        "manual_width_rep1": "",
        "manual_width_rep2": "",
        "manual_width_rep3": "",
        "manual_area_mm2": "",
    })
    out_xlsx = str(out_xlsx)
    Path(out_xlsx).parent.mkdir(parents=True, exist_ok=True)
    tpl.to_excel(out_xlsx, index=False)
    return out_xlsx


def run_validation_suite(
    paired_df: pd.DataFrame,
    trait_specs: Optional[List[Tuple[str, str, str, str]]] = None,
    out_dir: str | Path = "validation_output",
    title_suffix: str = "",
) -> Tuple[pd.DataFrame, str, str]:
    """Run full statistical validation and export 300 DPI PNG + vector SVG + summary Excel."""
    specs = trait_specs or [
        ("Kernel Length", "manual_length_mm", "auto_length_mm", "mm"),
        ("Kernel Width", "manual_width_mm", "auto_width_mm", "mm"),
        ("2D Projected Area", "manual_area_mm2", "auto_area_mm2", "mm^2"),
    ]
    valid_specs, metrics_rows, data_cache = [], [], []

    for name, mcol, acol, unit in specs:
        if acol not in paired_df.columns:
            continue
        try:
            ym = _collapse_replicates(paired_df, mcol).to_numpy(dtype=float)
            ya = pd.to_numeric(paired_df[acol], errors="coerce").to_numpy(dtype=float)
        except KeyError:
            continue
        mask = np.isfinite(ym) & np.isfinite(ya)
        if int(np.sum(mask)) < 3:
            continue
        m_dict = evaluate_trait_agreement(ym[mask], ya[mask], name, unit)
        metrics_rows.append(m_dict)
        valid_specs.append((name, unit, m_dict))
        data_cache.append((ym[mask], ya[mask]))

    if not valid_specs:
        raise ValueError("No valid paired trait columns found in input data.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics_rows)

    k_cols = len(valid_specs)
    fig, axes = plt.subplots(2, k_cols, figsize=(4.6 * k_cols, 7.8), dpi=300)
    if k_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    fig.patch.set_facecolor("#ffffff")
    palette = ["#1d4ed8", "#0d9488", "#d97706", "#7c3aed"]

    for col_idx, ((name, unit, m), (ym, ya)) in enumerate(zip(valid_specs, data_cache)):
        c = palette[col_idx % len(palette)]
        ax_top, ax_bot = axes[0, col_idx], axes[1, col_idx]

        lo = min(float(np.min(ym)), float(np.min(ya)))
        hi = max(float(np.max(ym)), float(np.max(ya)))
        pad = (hi - lo) * 0.12 if hi > lo else 0.5
        ax_top.plot([lo - pad, hi + pad], [lo - pad, hi + pad], linestyle="--", color="#64748b", lw=1.2)
        xs_line = np.linspace(lo - pad * 0.5, hi + pad * 0.5, 50)
        ax_top.plot(xs_line, m["Slope"] * xs_line + m["Intercept"], color=c, lw=1.8)
        ax_top.scatter(ym, ya, color=c, alpha=0.82, s=36, edgecolors="#ffffff", linewidths=0.5, zorder=3)

        stats_box = (
            f"n = {m['N']}\n"
            f"$R^2$ = {m['R2_Linear']:.4f}\n"
            f"ICC(2,1) = {m['ICC_2_1']:.4f}\n"
            f"MAE = {m['MAE']:.3f} {unit}\n"
            f"RMSE = {m['RMSE']:.3f} {unit}"
        )
        ax_top.text(
            0.04, 0.96, stats_box, transform=ax_top.transAxes,
            va="top", ha="left", fontsize=8.5, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
        )
        ax_top.set_title(f"{name} ({unit})", fontsize=10.5, fontweight="bold", color="#0f172a")
        ax_top.set_xlabel(f"Manual Reference ({unit})", fontsize=9)
        ax_top.set_ylabel(f"Maize Kernel Vision ({unit})", fontsize=9)
        ax_top.set_xlim(lo - pad, hi + pad)
        ax_top.set_ylim(lo - pad, hi + pad)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.grid(linestyle=":", alpha=0.45)

        avg = 0.5 * (ym + ya)
        diff = ya - ym
        bias, u_loa, l_loa = m["Bias_Mean"], m["LoA_Upper_95"], m["LoA_Lower_95"]
        ax_bot.axhspan(l_loa, u_loa, color=c, alpha=0.08)
        ax_bot.axhline(bias, color="#0f172a", lw=1.5, linestyle="-", label=f"Bias: {bias:+.3f}")
        ax_bot.axhline(u_loa, color="#dc2626", lw=1.2, linestyle="--", label=f"+1.96 SD: {u_loa:+.3f}")
        ax_bot.axhline(l_loa, color="#dc2626", lw=1.2, linestyle="--", label=f"-1.96 SD: {l_loa:+.3f}")
        ax_bot.axhline(0.0, color="#94a3b8", lw=0.8, linestyle=":")
        ax_bot.scatter(avg, diff, color=c, alpha=0.82, s=36, edgecolors="#ffffff", linewidths=0.5, zorder=3)

        span = max(abs(u_loa), abs(l_loa), float(np.max(np.abs(diff)))) * 1.45
        ax_bot.set_ylim(-span, span)
        ax_bot.set_title(f"Bland-Altman: {name}", fontsize=10, fontweight="bold", color="#0f172a")
        ax_bot.set_xlabel(f"Mean of Manual & Auto ({unit})", fontsize=9)
        ax_bot.set_ylabel(f"Auto - Manual ({unit})", fontsize=9)
        ax_bot.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)
        ax_bot.grid(linestyle=":", alpha=0.45)

    suptitle = "Maize Kernel Vision - Manual Caliper Validation & Bland-Altman Agreement"
    if title_suffix:
        suptitle += f" ({title_suffix})"
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", color="#0f172a")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    png_path = str(out_path / "validation_regression_bland_altman.png")
    svg_path = str(out_path / "validation_regression_bland_altman.svg")
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)

    xlsx_path = str(out_path / "validation_metrics_summary.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        metrics_df.to_excel(w, sheet_name="Validation_Metrics", index=False)
        paired_df.to_excel(w, sheet_name="Paired_Raw_Data", index=False)
    metrics_df.to_csv(out_path / "validation_metrics_summary.csv", index=False)

    return metrics_df, png_path, svg_path


def main() -> None:
    p = argparse.ArgumentParser(description="Maize Kernel Vision 0.0.1 - Manual Caliper Validation CLI")
    p.add_argument("--paired", help="Paired CSV/XLSX containing manual_* and auto_* columns")
    p.add_argument("--auto", help="Software output CSV/XLSX (merged with --manual on kernel_id)")
    p.add_argument("--manual", help="Manual caliper CSV/XLSX (merged with --auto on kernel_id)")
    p.add_argument("--create-template", default=None, help="Generate empty 3-rep caliper Excel template")
    p.add_argument("--output", default="validation_output", help="Output directory")
    args = p.parse_args()

    if args.create_template:
        out_tpl = Path(args.output) / "caliper_validation_template.xlsx"
        saved = create_caliper_template(args.create_template, out_tpl)
        print(f"[OK] Caliper recording template created: {saved}")
        return

    if args.paired:
        pp = Path(args.paired)
        df = pd.read_excel(pp) if pp.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(pp)
    elif args.auto and args.manual:
        pa, pm = Path(args.auto), Path(args.manual)
        da = pd.read_excel(pa) if pa.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(pa)
        dm = pd.read_excel(pm) if pm.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(pm)
        rename_map = {"length_mm": "auto_length_mm", "width_min_feret_mm": "auto_width_mm", "area_mm2": "auto_area_mm2"}
        da = da.rename(columns={k: v for k, v in rename_map.items() if k in da.columns and v not in da.columns})
        df = pd.merge(dm, da, on="kernel_id", how="inner")
    else:
        raise SystemExit("Provide either --paired <file>, (--auto + --manual), or --create-template <auto_file>.")

    mdf, png_p, svg_p = run_validation_suite(df, out_dir=args.output)
    print(mdf.to_string(index=False))
    print(f"\n[OK] Saved 300 DPI PNG: {png_p}\n[OK] Saved Vector SVG:  {svg_p}")


if __name__ == "__main__":
    main()
