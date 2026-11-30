"""Maize Kernel Vision 0.0.1 - 5-Page Streamlit Interactive Scientific GUI.

Run locally with:
    streamlit run maize_kernel_vision/app.py
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from maize_kernel_vision.core import (
    AnalysisConfig,
    analyze_image,
    export_batch_excel,
    export_gwas_matrix,
    render_distribution_plot,
    render_qc_overlays,
    summarize_kernels,
)
from maize_kernel_vision.validation import run_validation_suite

st.set_page_config(
    page_title="Maize Kernel Vision 0.0.1",
    page_icon="Maize",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Maize Kernel Vision 0.0.1")
st.caption("High-throughput maize kernel RGB image phenotyping, morphometric analysis & GWAS export")

# Session state
if "results" not in st.session_state:
    st.session_state.results = {}
if "excluded_ids" not in st.session_state:
    st.session_state.excluded_ids = {}  # {sample_id: set(kernel_id)}

page = st.sidebar.radio(
    "Workflow Steps",
    [
        "1. Image Upload",
        "2. Calibration & Processing",
        "3. Kernel Measurement & QC",
        "4. Statistical Analysis",
        "5. Export Results",
    ],
)

# Sidebar global parameters
st.sidebar.markdown("---")
st.sidebar.subheader("Core Parameters")
px_per_mm = st.sidebar.number_input("Scale (px / mm)", min_value=1.0, max_value=200.0, value=11.5, step=0.5)
use_aruco = st.sidebar.checkbox("Auto-calibrate via ArUco marker", value=False)
seg_method = st.sidebar.selectbox("Segmentation method", ["lab_delta_e", "otsu_gray", "hsv_saturation"])
enable_ws = st.sidebar.checkbox("Watershed touching-kernel split", value=True)
min_area_px = st.sidebar.slider("Min kernel area (px)", 200, 5000, 800, 100)
solidity_min = st.sidebar.slider("Min valid solidity", 0.70, 0.96, 0.84, 0.01)

# Page 1: Image Upload
if page == "1. Image Upload":
    st.subheader("Batch Image Import & Sample Metadata")
    uploaded = st.file_uploader(
        "Upload maize kernel top-down images (JPG / PNG / TIFF)",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        accept_multiple_files=True,
    )
    default_acc = st.text_input("Default Accession / Variety", value="B73")
    default_rep = st.text_input("Default Replicate", value="Rep1")

    if uploaded:
        st.session_state["uploaded_files"] = uploaded
        st.success(f"Loaded {len(uploaded)} image(s). Proceed to Step 2 to run segmentation & measurement.")
        cols = st.columns(min(4, len(uploaded)))
        for idx, f in enumerate(uploaded[:4]):
            cols[idx].image(f, caption=f.name, use_container_width=True)
        st.session_state["default_accession"] = default_acc
        st.session_state["default_replicate"] = default_rep

# Page 2: Calibration & Processing
elif page == "2. Calibration & Processing":
    st.subheader("Automatic Segmentation, Watershed Separation & Calibration")
    files = st.session_state.get("uploaded_files", [])
    if not files:
        st.info("Please upload at least one image in Step 1 first.")
    else:
        if st.button("Run Batch Phenotyping Pipeline", type="primary"):
            progress = st.progress(0.0)
            tmp_dir = Path(tempfile.mkdtemp(prefix="mkv_"))
            for i, uf in enumerate(files):
                img_path = tmp_dir / uf.name
                img_path.write_bytes(uf.getvalue())
                cfg = AnalysisConfig(
                    px_per_mm=px_per_mm,
                    use_aruco_calibration=use_aruco,
                    segmentation_method=seg_method,
                    enable_watershed=enable_ws,
                    min_area_px=min_area_px,
                    solidity_min_valid=solidity_min,
                    sample_id=img_path.stem,
                    accession=st.session_state.get("default_accession", "B73"),
                    replicate=st.session_state.get("default_replicate", "Rep1"),
                )
                res = analyze_image(img_path, cfg)
                st.session_state.results[cfg.sample_id] = res
                st.session_state.excluded_ids.setdefault(cfg.sample_id, set())
                progress.progress((i + 1) / len(files))
            st.success(f"Completed analysis on {len(files)} image(s).")

        if st.session_state.results:
            sel = st.selectbox("Inspect Processed Sample", list(st.session_state.results.keys()))
            res = st.session_state.results[sel]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Detected Kernels", res.qc_metrics["total_detected"])
            c2.metric("Valid Single Kernels", res.qc_metrics["valid_kernels"])
            c3.metric("Flagged Anomalies", res.qc_metrics["anomaly_kernels"])
            c4.metric("Valid Rate", f"{res.qc_metrics['valid_rate_pct']}%")

            overlay_dir = Path(tempfile.mkdtemp(prefix="mkv_ov_"))
            overlays = render_qc_overlays(cv2.imread(res.image_path), res, overlay_dir)
            tab1, tab2, tab3, tab4 = st.tabs(["Numbered IDs", "Feret Length/Width", "Binary Mask", "Anomaly QC"])
            tab1.image(overlays["numbered"], use_container_width=True)
            tab2.image(overlays["measurements"], use_container_width=True)
            tab3.image(overlays["mask"], use_container_width=True)
            tab4.image(overlays["anomalies"], use_container_width=True)

# Page 3: Kernel Measurement & Manual QC
elif page == "3. Kernel Measurement & QC":
    st.subheader("Per-Kernel Morphometric Table & Manual Exclusion")
    if not st.session_state.results:
        st.info("Run Step 2 first to generate kernel measurements.")
    else:
        sel = st.selectbox("Select Sample", list(st.session_state.results.keys()))
        res = st.session_state.results[sel]
        excl = st.session_state.excluded_ids.setdefault(sel, set())

        df = pd.DataFrame([k.to_flat_dict() for k in res.kernels])
        df["manual_excluded"] = df["kernel_id"].isin(excl)
        to_exclude = st.multiselect(
            "Select kernel IDs to exclude manually (e.g., touching / broken / mis-segmented)",
            options=df["kernel_id"].tolist(),
            default=sorted(excl),
        )
        st.session_state.excluded_ids[sel] = set(to_exclude)
        df["manual_excluded"] = df["kernel_id"].isin(st.session_state.excluded_ids[sel])
        st.dataframe(df, use_container_width=True, height=440)

# Page 4: Statistical Analysis
elif page == "4. Statistical Analysis":
    st.subheader("Sample Summary Statistics & Trait Distributions")
    if not st.session_state.results:
        st.info("Run Step 2 first.")
    else:
        sel = st.selectbox("Select Sample", list(st.session_state.results.keys()))
        res = st.session_state.results[sel]
        excl = st.session_state.excluded_ids.get(sel, set())
        kept = [k for k in res.kernels if k.kernel_id not in excl]
        summary_df = summarize_kernels(kept, valid_only=True)
        st.dataframe(summary_df, use_container_width=True)

        plot_path = Path(tempfile.mkdtemp(prefix="mkv_plt_")) / f"{sel}_dist.png"
        render_distribution_plot(res, plot_path)
        st.image(str(plot_path), use_container_width=True)

# Page 5: Export Results
elif page == "5. Export Results":
    st.subheader("Export Excel Workbook, CSV & GWAS-Ready Phenotype Matrix")
    if not st.session_state.results:
        st.info("Run Step 2 first.")
    else:
        all_results = list(st.session_state.results.values())
        gwas_df = export_gwas_matrix(all_results)
        st.markdown("**GWAS-Ready Sample/Accession Matrix (TASSEL / GAPIT / rMVP compatible)**")
        st.dataframe(gwas_df, use_container_width=True)

        tmp_xlsx = Path(tempfile.mkdtemp(prefix="mkv_exp_")) / "maize_kernel_phenotypes.xlsx"
        export_batch_excel(all_results, tmp_xlsx)
        st.download_button(
            "Download Complete Excel Workbook (.xlsx)",
            data=tmp_xlsx.read_bytes(),
            file_name="maize_kernel_phenotypes.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        csv_buf = io.StringIO()
        gwas_df.to_csv(csv_buf, index=False)
        st.download_button(
            "Download GWAS-Ready Matrix (.csv)",
            data=csv_buf.getvalue().encode("utf-8"),
            file_name="gwas_ready_phenotypes.csv",
            mime="text/csv",
        )


# Step 4: Built-in Manual Caliper Validation & Bland-Altman Tab (0.0.1)
st.markdown("---")
st.subheader(" Manual Caliper Validation & Bland-Altman / ICC(2,1) Evaluation (Figure 3)")
vc1, vc2 = st.columns([1, 2])
with vc1:
    val_upload = st.file_uploader("Upload paired validation table (manual_* & auto_* columns, .xlsx / .csv)", type=["xlsx", "csv"], key="val_up")
with vc2:
    if val_upload is not None:
        v_df = pd.read_excel(val_upload) if val_upload.name.lower().endswith(".xlsx") else pd.read_csv(val_upload)
        v_out = Path(tempfile.mkdtemp(prefix="mkv_val_"))
        try:
            mdf, v_png, v_svg = run_validation_suite(v_df, out_dir=v_out)
            st.dataframe(mdf, use_container_width=True)
            st.image(v_png, use_container_width=True)
            dl1, dl2 = st.columns(2)
            dl1.download_button("Download 300 DPI Validation Figure (.png)", data=Path(v_png).read_bytes(), file_name="Figure3_Validation_BlandAltman.png", mime="image/png")
            dl2.download_button("Download Vector Figure (.svg)", data=Path(v_svg).read_bytes(), file_name="Figure3_Validation_BlandAltman.svg", mime="image/svg+xml")
        except Exception as exc:
            st.error(f"Failed to parse validation table: {exc}")
    else:
        st.info("Upload a completed triplicate digital caliper Excel/CSV template (generate one via `python -m maize_kernel_vision.validation --create-template`).")
