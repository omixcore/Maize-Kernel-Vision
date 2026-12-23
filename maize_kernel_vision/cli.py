"""Command-line batch runner for Maize Kernel Vision v0.0.1 (RGB Color + Morphology + Annotated Graphics)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import (
    AnalysisConfig,
    KernelRecord,
    analyze_image,
    export_batch_excel,
    export_gwas_matrix,
    render_qc_overlays,
    render_rgb_annotated_image,
    render_v02_showcase_plot,
)
from .row_compare import analyze_row_comparison

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def render_batch_rgb_showcase(all_kernels: List[KernelRecord], out_png: str | Path) -> str:
    """Render a 2x2 publication-style RGB Color Phenotype Showcase across all batch groups."""
    df = pd.DataFrame([k.to_flat_dict() for k in all_kernels if k.status == "valid"])
    if df.empty:
        return ""

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), dpi=170)
    fig.patch.set_facecolor("#ffffff")
    groups = list(dict.fromkeys(df["accession"].tolist()))

    # Panel 1: Real Kernel Color Swatch Strip (one color tile per detected kernel!)
    ax1 = axes[0, 0]
    y_pos = 0
    yticks, ylabels = [], []
    for g in groups:
        sub = df[df["accession"] == g]
        n = len(sub)
        for i, (_, row) in enumerate(sub.iterrows()):
            rgb = (row["rgb_R"] / 255.0, row["rgb_G"] / 255.0, row["rgb_B"] / 255.0)
            ax1.add_patch(plt.Rectangle((i / max(n, 1), y_pos), 1.0 / max(n, 1), 0.72, facecolor=rgb, edgecolor="#ffffff", linewidth=0.5))
        yticks.append(y_pos + 0.36)
        ylabels.append(f"{g} (n={n})")
        y_pos += 1.0
    ax1.set_xlim(0, 1)
    ax1.set_ylim(-0.1, y_pos)
    ax1.set_yticks(yticks)
    ax1.set_yticklabels(ylabels, fontsize=9, fontweight="bold")
    ax1.set_xticks([])
    ax1.set_title("Per-Kernel Extracted sRGB Color Swatches", fontsize=10.5, fontweight="bold", color="#0f172a")
    for sp in ("top", "right", "bottom"):
        ax1.spines[sp].set_visible(False)

    # Panel 2: Mean R / G / B Channel Comparison by Group
    ax2 = axes[0, 1]
    x = np.arange(len(groups))
    w = 0.24
    r_means = [df[df["accession"] == g]["rgb_R"].mean() for g in groups]
    g_means = [df[df["accession"] == g]["rgb_G"].mean() for g in groups]
    b_means = [df[df["accession"] == g]["rgb_B"].mean() for g in groups]
    ax2.bar(x - w, r_means, width=w, label="R (Red)", color="#dc2626", alpha=0.85)
    ax2.bar(x, g_means, width=w, label="G (Green)", color="#16a34a", alpha=0.85)
    ax2.bar(x + w, b_means, width=w, label="B (Blue)", color="#2563eb", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=9, fontweight="bold")
    ax2.set_ylabel("Mean Channel Intensity (0–255)", fontsize=9)
    ax2.set_ylim(0, 265)
    ax2.set_title("Mean Kernel R / G / B Intensity by Group", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax2.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel 3: Endosperm Yellowness Index Distribution
    ax3 = axes[1, 0]
    data_yi = [df[df["accession"] == g]["yellow_index"].to_numpy() for g in groups]
    bp = ax3.boxplot(data_yi, positions=np.arange(1, len(groups) + 1), widths=0.45, patch_artist=True,
                     medianprops=dict(color="#0f172a", linewidth=1.6))
    box_cols = ["#16a34a", "#ea580c", "#2563eb", "#7c3aed"]
    for patch, c in zip(bp["boxes"], box_cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.32)
    ax3.set_xticks(np.arange(1, len(groups) + 1))
    ax3.set_xticklabels(groups, fontsize=9, fontweight="bold")
    ax3.set_ylabel("Yellowness Index = (R+G)/2 - B", fontsize=9)
    ax3.set_title("Kernel Yellowness Index (Carotenoid Proxy)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel 4: R vs B Scatter Colored by Each Kernel's Actual Extracted RGB!
    ax4 = axes[1, 1]
    real_colors = [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in zip(df["rgb_R"], df["rgb_G"], df["rgb_B"])]
    ax4.scatter(df["rgb_R"], df["rgb_B"], c=real_colors, s=55, edgecolors="#0f172a", linewidths=0.6)
    ax4.set_xlabel("Red Channel (R, 0–255)", fontsize=9)
    ax4.set_ylabel("Blue Channel (B, 0–255)", fontsize=9)
    ax4.set_title("Single-Kernel RGB Color Space (True Swatch Fill)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.grid(linestyle=":", alpha=0.4)

    fig.suptitle(
        f"Maize Kernel Vision v0.0.1 — Batch RGB Color Phenotypes (Total n={len(df)} kernels)",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = str(out_png)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    return out_png


def render_row_annotated_zoom(image_bgr: np.ndarray, kernels: List[KernelRecord], out_png: str | Path, title: str = "") -> str:
    """Render zoomed high-res annotated image for row-compare photos with RGB swatch dots."""
    if not kernels:
        return ""
    h, w = image_bgr.shape[:2]
    xs = [k.bbox_x for k in kernels] + [k.bbox_x + k.bbox_w for k in kernels]
    ys = [k.bbox_y for k in kernels] + [k.bbox_y + k.bbox_h for k in kernels]
    pad_x, pad_y = 36, 48
    x0, x1 = max(0, min(xs) - pad_x), min(w, max(xs) + pad_x)
    y0, y1 = max(0, min(ys) - pad_y), min(h, max(ys) + pad_y)
    crop = image_bgr[y0:y1, x0:x1].copy()
    up = 3 if (x1 - x0) < 600 else 1
    vis = cv2.resize(crop, (0, 0), fx=up, fy=up, interpolation=cv2.INTER_CUBIC) if up > 1 else crop
    fill_layer = vis.copy()

    groups = list(dict.fromkeys([k.accession for k in kernels]))
    g0 = groups[0] if groups else ""

    for k in kernels:
        pts = np.array([[(pt[0] - x0) * up, (pt[1] - y0) * up] for pt in k.contour_xy], dtype=np.int32)
        col = (70, 230, 120) if k.accession == g0 else (60, 175, 255)
        if len(pts) >= 3:
            cv2.polylines(vis, [pts], True, col, 2, cv2.LINE_AA)
        if k.embryo_contour_xy and len(k.embryo_contour_xy) >= 3:
            epts = np.array([[(pt[0] - x0) * up, (pt[1] - y0) * up] for pt in k.embryo_contour_xy], dtype=np.int32)
            cv2.fillPoly(fill_layer, [epts], (255, 220, 40))
            cv2.polylines(vis, [epts], True, (255, 240, 80), 1, cv2.LINE_AA)
    vis = cv2.addWeighted(fill_layer, 0.25, vis, 0.75, 0)

    for k in kernels:
        cx, cy = int(round((k.centroid_x - x0) * up)), int(round((k.centroid_y - y0) * up))
        is_top = (k.accession == g0)
        dy = -46 if is_top else 52
        swatch_bgr = (int(round(k.rgb_B)), int(round(k.rgb_G)), int(round(k.rgb_R)))
        cv2.circle(vis, (cx - 24, cy + dy - 4), 6, swatch_bgr, -1, cv2.LINE_AA)
        cv2.circle(vis, (cx - 24, cy + dy - 4), 6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, k.kernel_id, (cx - 14, cy + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, f"{k.rgb_hex}", (cx - 28, cy + dy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 240, 255), 1, cv2.LINE_AA)

    if title:
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (15, 23, 42), -1)
        cv2.putText(vis, title, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (248, 250, 252), 1, cv2.LINE_AA)

    out_png = str(out_png)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_png, vis)
    return out_png


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Maize Kernel Vision v0.0.1 Batch CLI (RGB + Morphology + Annotated Graphics)")
    p.add_argument("--input", required=True, help="Single image file or folder of images for batch processing")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--mode", default="scatter", choices=["scatter", "row_compare"], help="Batch analysis mode")
    p.add_argument("--row-labels", default="B73,Mutant", help="Comma-separated labels for row_compare mode")
    p.add_argument("--px-per-mm", type=float, default=11.5, help="Calibration scale (px/mm)")
    p.add_argument("--aruco", action="store_true", help="Enable 4-corner ArUco homography rectification")
    p.add_argument("--method", default="lab_delta_e", choices=["lab_delta_e", "otsu_gray", "hsv_saturation"])
    return p


def main() -> None:
    args = build_parser().parse_args()
    in_path, out_dir = Path(args.input), Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = out_dir / "annotated_images"
    plot_dir = out_dir / "plots"
    ann_dir.mkdir(exist_ok=True)
    plot_dir.mkdir(exist_ok=True)

    images = sorted([p for p in in_path.iterdir() if p.suffix.lower() in SUPPORTED_EXTS]) if in_path.is_dir() else [in_path]
    if not images:
        raise SystemExit(f"No supported images found in {in_path}")

    all_kernels: List[KernelRecord] = []
    batch_stats: List[pd.DataFrame] = []

    if args.mode == "row_compare":
        labels = [x.strip() for x in args.row_labels.split(",") if x.strip()]
        for img_p in images:
            rc = analyze_row_comparison(img_p, px_per_mm=args.px_per_mm, row_labels=labels, auto_crop=True)
            all_kernels.extend(rc.kernels)
            if not rc.stats_df.empty:
                sdf = rc.stats_df.copy()
                sdf.insert(0, "Image", img_p.name)
                batch_stats.append(sdf)
            img_bgr = cv2.imread(str(img_p))
            render_row_annotated_zoom(
                img_bgr,
                rc.kernels,
                ann_dir / f"{img_p.stem}_annotated_rgb.png",
                title=f"{img_p.name} | Row-Compare ({' vs '.join(rc.row_labels)}) | RGB Swatches & Embryo",
            )
    else:
        results = []
        for idx, img_p in enumerate(images, 1):
            cfg = AnalysisConfig(
                px_per_mm=args.px_per_mm,
                use_aruco_calibration=args.aruco,
                segmentation_method=args.method,
                sample_id=img_p.stem,
                accession=img_p.stem,
                replicate=f"Rep{idx}",
            )
            res = analyze_image(img_p, cfg)
            results.append(res)
            all_kernels.extend(res.kernels)
            img_vis = res.rectified_bgr if res.rectified_bgr is not None else cv2.imread(str(img_p))
            render_rgb_annotated_image(
                img_vis,
                res.kernels,
                ann_dir / f"{img_p.stem}_annotated_rgb.png",
                title=f"{img_p.name} | n={len(res.kernels)} kernels | RGB Swatches, Contours & Embryo",
            )
            render_v02_showcase_plot(res, plot_dir / f"{img_p.stem}_morphology_ekr.png")
        export_batch_excel(results, out_dir / "batch_phenotypes_rgb_v04.xlsx")

    # Save unified batch CSV + RGB showcase figure
    df_all = pd.DataFrame([k.to_flat_dict() for k in all_kernels])
    df_all.to_csv(out_dir / "batch_per_kernel_rgb_v04.csv", index=False)
    if args.mode == "row_compare":
        with pd.ExcelWriter(out_dir / "batch_phenotypes_rgb_v04.xlsx", engine="openpyxl") as w:
            df_all.to_excel(w, sheet_name="Per_Kernel_RGB_Morph", index=False)
            if batch_stats:
                pd.concat(batch_stats, ignore_index=True).to_excel(w, sheet_name="Row_Stats_Comparison", index=False)

    render_batch_rgb_showcase(all_kernels, plot_dir / "batch_rgb_color_phenotypes.png")
    print(f"[OK] v0.0.1 Batch processed {len(images)} image(s), {len(all_kernels)} total kernels -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
