"""Core CV, Embryo Sub-Structure Segmentation (EKR), Maize Shape Descriptors & ArUco Rectification (v0.0.1).

Key capabilities:
1. Embryo vs. Endosperm sub-structure segmentation inside each kernel -> Embryo-to-Kernel Area Ratio (EKR, %),
   Embryo Area (mm²), Endosperm Area (mm²), Embryo Length/Width, and Embryo Offset Ratio.
2. Maize-specific asymmetric geometry: automatic Crown vs. Tip polarity alignment, Taper Ratio (wedge ratio),
   Crown Width / Tip Width (mm), and Crown Dent Index (concavity depth % at the crown cap).
3. Full 4-corner ArUco homography perspective rectification + automatic px/mm calibration for the
   printable A4 calibration board (plus single-marker fallback).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage


@dataclass
class AnalysisConfig:
    """Configuration parameters for v0.0.1 single-image or batch phenotyping."""

    px_per_mm: float = 11.5
    use_aruco_calibration: bool = False
    aruco_marker_mm: float = 24.0
    board_outer_span_mm: Tuple[float, float] = (273.0, 186.0)  # A4 297x210 with 12mm margin
    rectified_px_per_mm: float = 10.0
    segmentation_method: str = "lab_delta_e"  # "lab_delta_e" | "otsu_gray" | "hsv_saturation"
    delta_e_threshold: Optional[float] = None
    min_area_px: int = 800
    max_area_px: int = 250000
    enable_watershed: bool = True
    watershed_min_distance_px: int = 24
    watershed_peak_ratio: float = 0.42
    morph_kernel_size: int = 5
    border_margin_px: int = 3
    solidity_min_valid: float = 0.84
    area_iqr_factor: float = 1.8
    enable_embryo_segmentation: bool = True
    sample_id: str = "Sample_01"
    accession: str = "B73"
    replicate: str = "Rep1"


@dataclass
class KernelRecord:
    """Full v0.0.1 morphometric, sub-structure (embryo/endosperm), shape, and color record."""

    sample_id: str
    accession: str
    replicate: str
    kernel_id: str
    status: str
    centroid_x: float
    centroid_y: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    area_px: float
    # Core 12 morphological traits
    length_mm: float
    width_min_feret_mm: float
    width_perp_mm: float
    area_mm2: float
    perimeter_mm: float
    aspect_ratio: float
    circularity: float
    equiv_diameter_mm: float
    major_axis_mm: float
    minor_axis_mm: float
    eccentricity: float
    solidity: float
    orientation_deg: float
    # v0.0.1 Maize-specific asymmetric shape traits
    crown_width_mm: float
    tip_width_mm: float
    taper_ratio: float
    crown_dent_index_pct: float
    # v0.0.1 Embryo / Endosperm sub-structure traits (oil-related proxy)
    embryo_area_mm2: float
    endosperm_area_mm2: float
    ekr_pct: float
    embryo_length_mm: float
    embryo_width_mm: float
    # v0.0.1 RGB color traits (whole kernel + endosperm-only + hex + yellowness)
    rgb_R: float
    rgb_G: float
    rgb_B: float
    rgb_R_sd: float
    rgb_G_sd: float
    rgb_B_sd: float
    endo_R: float
    endo_G: float
    endo_B: float
    yellow_index: float
    rgb_hex: str
    # CIE-Lab color traits
    color_L: float
    color_a: float
    color_b: float
    # Geometry for vector overlays / UI (excluded from flat CSV)
    feret_p1: Tuple[float, float] = field(default=(0.0, 0.0), repr=False)
    feret_p2: Tuple[float, float] = field(default=(0.0, 0.0), repr=False)
    perp_p1: Tuple[float, float] = field(default=(0.0, 0.0), repr=False)
    perp_p2: Tuple[float, float] = field(default=(0.0, 0.0), repr=False)
    contour_xy: List[List[int]] = field(default_factory=list, repr=False)
    embryo_contour_xy: List[List[int]] = field(default_factory=list, repr=False)

    def to_flat_dict(self) -> Dict[str, object]:
        d = asdict(self)
        for k in ("feret_p1", "feret_p2", "perp_p1", "perp_p2", "contour_xy", "embryo_contour_xy"):
            d.pop(k, None)
        return d


@dataclass
class SampleAnalysisResult:
    """Complete v0.0.1 analysis outputs for a single image."""

    image_path: str
    image_width: int
    image_height: int
    px_per_mm: float
    calibration_source: str
    config: AnalysisConfig
    kernels: List[KernelRecord]
    summary_df: pd.DataFrame
    qc_metrics: Dict[str, object]
    mask_binary: np.ndarray = field(repr=False)
    label_map: np.ndarray = field(repr=False)
    rectified_bgr: Optional[np.ndarray] = field(default=None, repr=False)


TRAIT_COLUMNS = [
    "length_mm",
    "width_min_feret_mm",
    "width_perp_mm",
    "area_mm2",
    "perimeter_mm",
    "aspect_ratio",
    "circularity",
    "equiv_diameter_mm",
    "major_axis_mm",
    "minor_axis_mm",
    "eccentricity",
    "solidity",
    "orientation_deg",
    "crown_width_mm",
    "tip_width_mm",
    "taper_ratio",
    "crown_dent_index_pct",
    "embryo_area_mm2",
    "endosperm_area_mm2",
    "ekr_pct",
    "embryo_length_mm",
    "embryo_width_mm",
    "rgb_R",
    "rgb_G",
    "rgb_B",
    "endo_R",
    "endo_G",
    "endo_B",
    "yellow_index",
    "color_L",
    "color_a",
    "color_b",
]


def rectify_and_calibrate_board(
    image_bgr: np.ndarray,
    marker_mm: float = 24.0,
    board_outer_span_mm: Tuple[float, float] = (273.0, 186.0),
    target_px_per_mm: float = 10.0,
) -> Tuple[np.ndarray, Optional[float], str]:
    """Detect 4 corner ArUco markers (IDs 0,1,2,3) for homography perspective rectification & px/mm scale.

    Falls back to single-marker scale estimation if fewer than 4 corner markers are visible.
    """
    if not hasattr(cv2, "aruco"):
        return image_bgr, None, "aruco_unavailable"

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(image_bgr)
    if ids is None or len(corners) == 0:
        return image_bgr, None, "aruco_not_found"

    id_to_corners = {int(i[0]): c[0] for i, c in zip(ids, corners)}

    # Full 4-corner perspective rectification (IDs 0=TL, 1=TR, 2=BR, 3=BL)
    if all(k in id_to_corners for k in (0, 1, 2, 3)):
        # Outer corners of each marker: TL->pt0, TR->pt1, BR->pt2, BL->pt3
        src_pts = np.array(
            [
                id_to_corners[0][0],
                id_to_corners[1][1],
                id_to_corners[2][2],
                id_to_corners[3][3],
            ],
            dtype=np.float32,
        )
        span_w_mm, span_h_mm = board_outer_span_mm
        out_w = int(round(span_w_mm * target_px_per_mm))
        out_h = int(round(span_h_mm * target_px_per_mm))
        dst_pts = np.array(
            [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
            dtype=np.float32,
        )
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(image_bgr, H_mat, (out_w, out_h), flags=cv2.INTER_CUBIC)
        # Crop strictly to inner tray region (exclude the 4 markers & color strip from kernel detection)
        mx = int(round((marker_mm + 7.5) * target_px_per_mm))
        my_top = int(round(10.5 * target_px_per_mm))
        my_bot = int(round(26.5 * target_px_per_mm))
        tray_crop = warped[my_top : max(my_top + 10, out_h - my_bot), mx : max(mx + 10, out_w - mx)]
        return tray_crop, target_px_per_mm, "aruco_homography_4corner"

    # Fallback: single-marker scale only
    side_lengths = []
    for c in corners:
        pts = c[0]
        for i in range(4):
            side_lengths.append(float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])))
    mean_side_px = float(np.mean(side_lengths))
    if mean_side_px > 10.0 and marker_mm > 0:
        return image_bgr, mean_side_px / marker_mm, "aruco_single_scale"
    return image_bgr, None, "aruco_failed"


def _estimate_background_lab(lab_img: np.ndarray, border_width: int = 20) -> np.ndarray:
    h, w = lab_img.shape[:2]
    bw = max(5, min(border_width, h // 10, w // 10))
    strips = np.concatenate(
        [
            lab_img[:bw, :, :].reshape(-1, 3),
            lab_img[-bw:, :, :].reshape(-1, 3),
            lab_img[:, :bw, :].reshape(-1, 3),
            lab_img[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(strips.astype(np.float32), axis=0)


def segment_foreground(image_bgr: np.ndarray, config: AnalysisConfig) -> np.ndarray:
    """Shadow-resistant Lab Delta-E foreground segmentation."""
    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    if config.segmentation_method == "lab_delta_e":
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_lab = _estimate_background_lab(lab)
        diff = lab - bg_lab[None, None, :]
        delta_e = np.sqrt(0.35 * (diff[:, :, 0] ** 2) + (diff[:, :, 1] ** 2) + (diff[:, :, 2] ** 2))
        de_u8 = np.clip(delta_e, 0, 255).astype(np.uint8)
        if config.delta_e_threshold is not None:
            _, binary = cv2.threshold(de_u8, int(config.delta_e_threshold), 255, cv2.THRESH_BINARY)
        else:
            otsu_val, binary = cv2.threshold(de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if otsu_val < 18:
                _, binary = cv2.threshold(de_u8, 22, 255, cv2.THRESH_BINARY)
    elif config.segmentation_method == "hsv_saturation":
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        _, binary = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(binary > 0) > 0.55:
            binary = cv2.bitwise_not(binary)

    k = max(3, config.morph_kernel_size | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = (ndimage.binary_fill_holes(binary > 0).astype(np.uint8)) * 255
    return binary


def separate_instances(image_bgr: np.ndarray, binary_mask: np.ndarray, config: AnalysisConfig) -> np.ndarray:
    """Instance separation preserving exact isolated contours and smoothly splitting touching necks."""
    num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if not config.enable_watershed or num_cc <= 1:
        out = np.zeros_like(cc_labels, dtype=np.int32)
        next_id = 1
        for cid in range(1, num_cc):
            area = cc_stats[cid, cv2.CC_STAT_AREA]
            if config.min_area_px <= area <= config.max_area_px:
                out[cc_labels == cid] = next_id
                next_id += 1
        return out

    dist = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (7, 7), 1.5)

    comp_maxima = []
    for cid in range(1, num_cc):
        area = cc_stats[cid, cv2.CC_STAT_AREA]
        if area >= config.min_area_px:
            x, y, w, h = (
                cc_stats[cid, cv2.CC_STAT_LEFT],
                cc_stats[cid, cv2.CC_STAT_TOP],
                cc_stats[cid, cv2.CC_STAT_WIDTH],
                cc_stats[cid, cv2.CC_STAT_HEIGHT],
            )
            sub_mask = cc_labels[y : y + h, x : x + w] == cid
            comp_maxima.append(float(np.max(dist_smooth[y : y + h, x : x + w][sub_mask])))

    if not comp_maxima:
        return np.zeros(binary_mask.shape, dtype=np.int32)

    min_peak_height = max(5.0, float(np.median(comp_maxima)) * config.watershed_peak_ratio)
    footprint_size = max(9, int(config.watershed_min_distance_px) | 1)
    local_max = (
        (dist_smooth == ndimage.maximum_filter(dist_smooth, size=footprint_size))
        & (dist_smooth >= min_peak_height)
        & (binary_mask > 0)
    )
    seed_mask = cv2.dilate(local_max.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1)

    final_labels = np.zeros(binary_mask.shape, dtype=np.int32)
    next_id = 1

    for cid in range(1, num_cc):
        area = int(cc_stats[cid, cv2.CC_STAT_AREA])
        if area < config.min_area_px or area > config.max_area_px:
            continue
        x, y, w, h = (
            cc_stats[cid, cv2.CC_STAT_LEFT],
            cc_stats[cid, cv2.CC_STAT_TOP],
            cc_stats[cid, cv2.CC_STAT_WIDTH],
            cc_stats[cid, cv2.CC_STAT_HEIGHT],
        )
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(binary_mask.shape[1], x + w + 2), min(binary_mask.shape[0], y + h + 2)
        sub_cc = cc_labels[y0:y1, x0:x1] == cid
        sub_seeds = (seed_mask[y0:y1, x0:x1] > 0) & sub_cc
        n_seeds, sub_markers = cv2.connectedComponents(sub_seeds.astype(np.uint8))

        if n_seeds <= 2:
            final_labels[y0:y1, x0:x1][sub_cc] = next_id
            next_id += 1
        else:
            dist_stack = np.stack(
                [ndimage.distance_transform_edt(sub_markers != sid) for sid in range(1, n_seeds)],
                axis=0,
            )
            assigned = np.argmin(dist_stack, axis=0) + 1
            for sid in range(1, n_seeds):
                reg = (assigned == sid) & sub_cc
                if int(np.sum(reg)) >= config.min_area_px:
                    final_labels[y0:y1, x0:x1][reg] = next_id
                    next_id += 1

    return final_labels


def _compute_feret_geometry(contour: np.ndarray):
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float64)
    if len(hull) < 3:
        x, y, w, h = cv2.boundingRect(contour)
        p1, p2 = (float(x), float(y + h / 2)), (float(x + w), float(y + h / 2))
        q1, q2 = (float(x + w / 2), float(y)), (float(x + w / 2), float(y + h))
        return float(max(w, h)), float(min(w, h)), float(min(w, h)), p1, p2, q1, q2

    diff = hull[:, None, :] - hull[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=2))
    idx_flat = int(np.argmax(dist_mat))
    i_max, j_max = divmod(idx_flat, len(hull))
    max_feret_px = float(dist_mat[i_max, j_max])
    p1 = (float(hull[i_max, 0]), float(hull[i_max, 1]))
    p2 = (float(hull[j_max, 0]), float(hull[j_max, 1]))

    axis = hull[j_max] - hull[i_max]
    norm = float(np.linalg.norm(axis))
    if norm < 1e-6:
        perp_width_px = 0.0
        q1, q2 = p1, p2
    else:
        u = axis / norm
        n = np.array([-u[1], u[0]])
        proj_n = hull @ n
        min_idx = int(np.argmin(proj_n))
        max_idx = int(np.argmax(proj_n))
        perp_width_px = float(proj_n[max_idx] - proj_n[min_idx])
        mid_u = 0.5 * ((hull[i_max] @ u) + (hull[j_max] @ u))
        q1_arr = mid_u * u + proj_n[min_idx] * n
        q2_arr = mid_u * u + proj_n[max_idx] * n
        q1 = (float(q1_arr[0]), float(q1_arr[1]))
        q2 = (float(q2_arr[0]), float(q2_arr[1]))

    min_feret_px = float("inf")
    m = len(hull)
    for k in range(m):
        edge = hull[(k + 1) % m] - hull[k]
        elen = float(np.linalg.norm(edge))
        if elen < 1e-6:
            continue
        normal = np.array([-edge[1] / elen, edge[0] / elen])
        proj = hull @ normal
        breadth = float(np.max(proj) - np.min(proj))
        if breadth < min_feret_px:
            min_feret_px = breadth
    if not math.isfinite(min_feret_px):
        min_feret_px = perp_width_px

    return max_feret_px, min_feret_px, perp_width_px, p1, p2, q1, q2


def _compute_maize_asymmetry_traits(
    contour: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    scale: float,
) -> Tuple[float, float, float, float]:
    """Compute Crown Width (mm), Tip Width (mm), Taper Ratio (Crown/Tip), and Crown Dent Index (%).

    Projects contour vertices onto the Max-Feret principal axis and measures cross-sectional breadth
    at the wider 22%-34% band (Crown) vs. narrower 66%-78% band (Tip/Pedicel), then computes
    maximum inward concavity depth at the crown cap relative to the convex hull.
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    axis = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=np.float64)
    L = float(np.linalg.norm(axis))
    if L < 1e-6 or len(pts) < 10:
        return 0.0, 0.0, 1.0, 0.0

    u = axis / L
    n = np.array([-u[1], u[0]])
    rel = pts - np.array(p1, dtype=np.float64)
    t = (rel @ u) / L  # normalized position in [0, 1]
    v = rel @ n        # lateral coordinate

    def band_width(t_lo: float, t_hi: float) -> float:
        sel = v[(t >= t_lo) & (t <= t_hi)]
        if len(sel) < 2:
            return 0.0
        return float(np.max(sel) - np.min(sel))

    w_end_a = band_width(0.18, 0.32)
    w_end_b = band_width(0.68, 0.82)

    # Orient so Crown is the wider end (t near 0) and Tip is the narrower end (t near 1)
    if w_end_b > w_end_a:
        crown_px, tip_px = w_end_b, w_end_a
        t = 1.0 - t
    else:
        crown_px, tip_px = w_end_a, w_end_b

    crown_mm = crown_px / scale
    tip_mm = tip_px / scale
    taper_ratio = crown_px / tip_px if tip_px > 1e-3 else 1.0

    # Crown Dent Index: maximum inward concavity along crown cap (t <= 0.25)
    # Measured as max distance from crown contour points back to the crown's local convex boundary
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    dent_depth_px = 0.0
    if hull_idx is not None and len(hull_idx) >= 3:
        try:
            defects = cv2.convexityDefects(contour, hull_idx)
            if defects is not None:
                for d in defects[:, 0, :]:
                    far_idx = int(d[2])
                    depth = float(d[3]) / 256.0
                    if t[far_idx] <= 0.30 and depth > dent_depth_px:
                        dent_depth_px = depth
        except cv2.error:
            dent_depth_px = 0.0

    dent_index_pct = (dent_depth_px / L) * 100.0
    return crown_mm, tip_mm, taper_ratio, dent_index_pct


def _smooth_closed_contour_fourier(
    pts: np.ndarray,
    n_harmonics: int = 1,
    n_out: int = 64,
) -> np.ndarray:
    """Smooth a closed 2D contour using low-order elliptic Fourier descriptors."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 8:
        return pts
    closed = np.vstack([pts, pts[0]])
    seg = np.sqrt(np.sum(np.diff(closed, axis=0) ** 2, axis=1))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return pts
    s_uni = np.linspace(0.0, s[-1], n_out, endpoint=False)
    x_uni = np.interp(s_uni, s, closed[:, 0])
    y_uni = np.interp(s_uni, s, closed[:, 1])
    z = x_uni + 1j * y_uni
    Z = np.fft.fft(z)
    Z_filt = np.zeros_like(Z)
    k = min(n_harmonics, n_out // 2 - 1)
    Z_filt[0] = Z[0]
    Z_filt[1 : k + 1] = Z[1 : k + 1]
    Z_filt[-k:] = Z[-k:]
    z_sm = np.fft.ifft(Z_filt)
    return np.column_stack([z_sm.real, z_sm.imag])


def _segment_embryo_substructure(
    image_bgr: np.ndarray,
    inst_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    scale: float,
    tray_L_ref: Optional[float] = None,
) -> Tuple[float, float, float, float, List[List[int]]]:
    """Segment the pale visible embryo (scutellum) inside a single kernel mask.

    Uses a specular-free chromaticity field (R - B, invariant to neutral white
    glare under the dichromatic reflection model) normalized per kernel, coupled
    with mild tray-relative luminance-exposure compensation (L_p75) and a 2-pass
    periodic Polar Dynamic Programming (PolarDP) contour solver that snaps
    directly onto the outward radial d(R - B)/dr gradient ridge, followed by
    5th-order elliptic Fourier boundary smoothing.

    Returns: (embryo_area_mm2, embryo_length_mm, embryo_width_mm, ekr_pct, embryo_contour_xy).
    """
    h_img, w_img = image_bgr.shape[:2]
    pad = 4
    bx0, by0, bw0, bh0 = bbox
    bx = max(0, bx0 - pad)
    by = max(0, by0 - pad)
    bx1 = min(w_img, bx0 + bw0 + pad)
    by1 = min(h_img, by0 + bh0 + pad)
    bw, bh = bx1 - bx, by1 - by
    roi_bgr = image_bgr[by:by1, bx:bx1]
    roi_mask = inst_mask[by:by1, bx:bx1] > 0
    kernel_area_px = float(np.sum(roi_mask))
    if kernel_area_px < 400:
        return 0.0, 0.0, 0.0, 0.0, []

    # 1. Gentle rim erosion (2.5% of min dim) solely for quantile & seed estimation
    erode_r = max(1, int(round(min(bw, bh) * 0.025)))
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
    interior = cv2.erode(roi_mask.astype(np.uint8) * 255, k_er) > 0
    if int(np.sum(interior)) < 150:
        interior = roi_mask

    # 2. Specular-free yellow chromaticity field (R - B) + quantile normalization
    blur = cv2.GaussianBlur(roi_bgr, (5, 5), 0).astype(np.float32)
    B, G, R = blur[:, :, 0], blur[:, :, 1], blur[:, :, 2]
    gray = 0.299 * R + 0.587 * G + 0.114 * B
    sig = R - B
    sig_int = sig[interior]
    lo, hi = float(np.percentile(sig_int, 8)), float(np.percentile(sig_int, 88))
    if hi - lo < 5.0:
        return 0.0, 0.0, 0.0, 0.0, []
    E_field = (sig - lo) / (hi - lo)

    # 3. Initial embryo centroid from the largest purest-pale connected component
    t_seed = float(np.percentile(E_field[interior], 18))
    seed_m = ((E_field <= t_seed) & interior).astype(np.uint8) * 255
    num_c, c_lbl, c_stats, _ = cv2.connectedComponentsWithStats(seed_m, connectivity=8)
    if num_c <= 1:
        return 0.0, 0.0, 0.0, 0.0, []
    best_cid = 1 + int(np.argmax(c_stats[1:, cv2.CC_STAT_AREA]))
    sy, sx = np.where(c_lbl == best_cid)
    cy, cx = float(np.mean(sy)), float(np.mean(sx))

    # 4. Tray-relative luminance exposure compensation for sRGB white-compression
    L_p75 = float(np.percentile(gray[interior], 75))
    L_ref = float(tray_L_ref) if tray_L_ref is not None else 204.71
    alpha_base = 0.24
    L_gain = 0.16
    eff_alpha = float(np.clip(alpha_base - L_gain * (L_p75 - L_ref) / 20.0, 0.05, 0.45))

    # 5. Two-pass periodic Polar Dynamic Programming contour solver
    n_theta, n_r = 72, 64
    w_grad = 0.25
    lam_smooth = 2.0
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    max_possible = float(np.hypot(bw, bh))
    r_probe = np.linspace(0.0, max_possible, int(max_possible) + 2)
    u_grid = np.linspace(0.15, 0.98, n_r)
    r_weight = u_grid[None, :]
    r_w_sum = float(np.sum(u_grid))
    idx_r = np.arange(n_r)
    dr_mat = (idx_r[:, None] - idx_r[None, :]) / float(n_r)
    smooth_cost = lam_smooth * (dr_mat * dr_mat)

    sm_pts = None
    sm_mask = np.zeros((bh, bw), dtype=np.uint8)
    roi_mask_u8 = roi_mask.astype(np.uint8) * 255
    for _ in range(2):
        r_max_arr = np.zeros(n_theta, dtype=np.float32)
        for ti in range(n_theta):
            xs = np.round(cx + r_probe * cos_t[ti]).astype(int)
            ys = np.round(cy + r_probe * sin_t[ti]).astype(int)
            inb = (xs >= 0) & (xs < bw) & (ys >= 0) & (ys < bh)
            valid = np.zeros_like(inb)
            valid[inb] = roi_mask[ys[inb], xs[inb]]
            if np.any(valid):
                r_max_arr[ti] = max(6.0, float(r_probe[np.where(valid)[0][-1]]))
            else:
                r_max_arr[ti] = 6.0

        E_pol = np.zeros((n_theta, n_r), dtype=np.float32)
        for ti in range(n_theta):
            rs = u_grid * r_max_arr[ti]
            xs = np.clip(cx + rs * cos_t[ti], 0.0, bw - 1.001)
            ys = np.clip(cy + rs * sin_t[ti], 0.0, bh - 1.001)
            E_pol[ti] = ndimage.map_coordinates(E_field, [ys, xs], order=1)

        dE_du = np.maximum(0.0, np.gradient(E_pol, axis=1))
        dE_du[:, -4:] = 0.0  # Guard against outer kernel-background border edge
        gs_scale = float(np.percentile(dE_du[:, :-4], 95)) + 1e-4
        grad_norm = np.clip(dE_du / gs_scale, 0.0, 2.0)

        reg_cost = np.cumsum((E_pol - eff_alpha) * r_weight, axis=1) / r_w_sum * 4.0
        node_cost = reg_cost - w_grad * grad_norm

        # Two-lap circular DP to enforce smooth periodic closure
        cost_2 = np.vstack([node_cost, node_cost])
        T2 = cost_2.shape[0]
        dp = np.zeros_like(cost_2)
        ptr = np.zeros((T2, n_r), dtype=np.int32)
        dp[0] = cost_2[0]
        for t in range(1, T2):
            trans = dp[t - 1][:, None] + smooth_cost
            best_prev = np.argmin(trans, axis=0)
            dp[t] = cost_2[t] + trans[best_prev, idx_r]
            ptr[t] = best_prev
        path = np.zeros(T2, dtype=np.int32)
        path[-1] = int(np.argmin(dp[-1]))
        for t in range(T2 - 2, -1, -1):
            path[t] = ptr[t + 1, path[t + 1]]
        r_idx = path[n_theta:]

        rs_opt = u_grid[r_idx] * r_max_arr
        pts = np.column_stack([cx + rs_opt * cos_t, cy + rs_opt * sin_t])
        sm_pts = _smooth_closed_contour_fourier(pts, n_harmonics=5, n_out=64)
        sm_mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(sm_mask, [np.round(sm_pts).astype(np.int32)], 255)
        sm_mask = cv2.bitwise_and(sm_mask, roi_mask_u8)
        py, px = np.where(sm_mask > 0)
        if len(py) > 50:
            cy, cx = float(np.mean(py)), float(np.mean(px))

    if sm_pts is None:
        return 0.0, 0.0, 0.0, 0.0, []
    sm_cnts, _ = cv2.findContours(sm_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not sm_cnts:
        return 0.0, 0.0, 0.0, 0.0, []
    final_cnt = max(sm_cnts, key=cv2.contourArea)
    emb_area_px = float(np.sum(sm_mask > 0))
    ekr_pct = min(65.0, (emb_area_px / max(kernel_area_px, 1.0)) * 100.0)

    if len(final_cnt) >= 5:
        (_, _), (ax1, ax2), _ = cv2.fitEllipse(final_cnt)
        emb_len_mm = max(ax1, ax2) / scale
        emb_wid_mm = min(ax1, ax2) / scale
    else:
        _, _, ew, eh = cv2.boundingRect(final_cnt)
        emb_len_mm = max(ew, eh) / scale
        emb_wid_mm = min(ew, eh) / scale

    emb_area_mm2 = emb_area_px / (scale * scale)
    pts_global = (np.round(sm_pts).astype(int) + np.array([[bx, by]])).tolist()
    return emb_area_mm2, emb_len_mm, emb_wid_mm, ekr_pct, pts_global

def extract_kernel_records(
    image_bgr: np.ndarray,
    label_map: np.ndarray,
    px_per_mm: float,
    config: AnalysisConfig,
) -> List[KernelRecord]:
    """Extract all 12 core traits + 4 maize shape traits + 5 embryo traits + 3 Lab color traits."""
    h, w = image_bgr.shape[:2]
    lab_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    raw_records: List[KernelRecord] = []
    label_ids = [int(i) for i in np.unique(label_map) if i > 0]
    centroids = []
    for lid in label_ids:
        ys, xs = np.where(label_map == lid)
        centroids.append((lid, float(np.mean(xs)), float(np.mean(ys))))
    centroids.sort(key=lambda item: (int(item[2] // 80), item[1]))

    scale = max(px_per_mm, 1e-6)
    _tray_lp75 = []
    for _lid, _, _ in centroids:
        _ys, _xs = np.where(label_map == _lid)
        if len(_ys) < 400:
            continue
        _sub = cv2.GaussianBlur(
            image_bgr[int(_ys.min()):int(_ys.max())+1, int(_xs.min()):int(_xs.max())+1], (5, 5), 0
        ).astype(np.float32)
        _gray = 0.299 * _sub[:, :, 2] + 0.587 * _sub[:, :, 1] + 0.114 * _sub[:, :, 0]
        _m = label_map[int(_ys.min()):int(_ys.max())+1, int(_xs.min()):int(_xs.max())+1] == _lid
        _tray_lp75.append(float(np.percentile(_gray[_m], 75)))
    tray_L_ref = float(np.median(_tray_lp75)) if _tray_lp75 else 204.71

    for seq_idx, (lid, cx, cy) in enumerate(centroids, start=1):
        inst_mask = (label_map == lid).astype(np.uint8) * 255
        contours, _ = cv2.findContours(inst_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area_px = float(cv2.contourArea(contour))
        if area_px < config.min_area_px:
            continue

        perim_px = float(cv2.arcLength(contour, True))
        bx, by, bw, bh = cv2.boundingRect(contour)
        max_f_px, min_f_px, perp_w_px, p1, p2, q1, q2 = _compute_feret_geometry(contour)
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = area_px / hull_area if hull_area > 0 else 0.0

        if len(contour) >= 5:
            (_, _), (ax1, ax2), angle = cv2.fitEllipse(contour)
            major_px, minor_px, orientation_deg = max(ax1, ax2), min(ax1, ax2), float(angle)
        else:
            major_px, minor_px, orientation_deg = max_f_px, min_f_px, 0.0

        eccentricity = math.sqrt(max(0.0, 1.0 - (minor_px / major_px) ** 2)) if major_px > 1e-6 else 0.0

        length_mm = max_f_px / scale
        width_min_feret_mm = min_f_px / scale
        width_perp_mm = perp_w_px / scale
        area_mm2 = area_px / (scale * scale)
        perimeter_mm = perim_px / scale
        aspect_ratio = length_mm / width_min_feret_mm if width_min_feret_mm > 1e-6 else 0.0
        circularity = (4.0 * math.pi * area_px) / (perim_px * perim_px) if perim_px > 1e-6 else 0.0
        equiv_diam_mm = math.sqrt((4.0 * area_mm2) / math.pi) if area_mm2 > 0 else 0.0
        major_mm, minor_mm = major_px / scale, minor_px / scale

        # v0.0.1 Maize asymmetric shape traits
        crown_w_mm, tip_w_mm, taper_ratio, dent_idx_pct = _compute_maize_asymmetry_traits(contour, p1, p2, scale)

        # v0.0.1 Embryo sub-structure segmentation
        if config.enable_embryo_segmentation:
            emb_area, emb_len, emb_wid, ekr_pct, emb_pts = _segment_embryo_substructure(image_bgr, inst_mask, (bx, by, bw, bh), scale, tray_L_ref=tray_L_ref)
        else:
            emb_area, emb_len, emb_wid, ekr_pct, emb_pts = 0.0, 0.0, 0.0, 0.0, []
        endo_area = max(0.0, area_mm2 - emb_area)

        # Eroded interior mask (exclude 2px rim to prevent background color bleed)
        k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inner_mask = cv2.erode(inst_mask, k_rim, iterations=1) > 0
        if int(np.sum(inner_mask)) < 30:
            inner_mask = (label_map == lid)

        # Whole-kernel sRGB (OpenCV BGR -> RGB)
        pix_bgr = image_bgr[inner_mask].astype(np.float32)
        r_mean, g_mean, b_mean = float(np.mean(pix_bgr[:, 2])), float(np.mean(pix_bgr[:, 1])), float(np.mean(pix_bgr[:, 0]))
        r_sd, g_sd, b_sd = float(np.std(pix_bgr[:, 2])), float(np.std(pix_bgr[:, 1])), float(np.std(pix_bgr[:, 0]))
        rgb_hex = f"#{int(round(r_mean)):02X}{int(round(g_mean)):02X}{int(round(b_mean)):02X}"
        yellow_idx = 0.5 * (r_mean + g_mean) - b_mean

        # Endosperm-only RGB (excluding detected embryo polygon)
        if emb_pts and len(emb_pts) >= 3:
            emb_full = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(emb_full, [np.array(emb_pts, dtype=np.int32)], 255)
            endo_mask = inner_mask & (emb_full == 0)
            if int(np.sum(endo_mask)) >= 30:
                epix = image_bgr[endo_mask].astype(np.float32)
                endo_r, endo_g, endo_b = float(np.mean(epix[:, 2])), float(np.mean(epix[:, 1])), float(np.mean(epix[:, 0]))
            else:
                endo_r, endo_g, endo_b = r_mean, g_mean, b_mean
        else:
            endo_r, endo_g, endo_b = r_mean, g_mean, b_mean

        # CIE-Lab color
        pix_lab = lab_img[inner_mask]
        c_L = float(np.mean(pix_lab[:, 0])) * (100.0 / 255.0)
        c_a = float(np.mean(pix_lab[:, 1])) - 128.0
        c_b = float(np.mean(pix_lab[:, 2])) - 128.0

        m = config.border_margin_px
        touches_border = (bx <= m) or (by <= m) or (bx + bw >= w - m) or (by + bh >= h - m)
        status = "border_clipped" if touches_border else "valid"

        eps = 0.008 * perim_px
        approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2).tolist()

        raw_records.append(
            KernelRecord(
                sample_id=config.sample_id,
                accession=config.accession,
                replicate=config.replicate,
                kernel_id=f"K{seq_idx:03d}",
                status=status,
                centroid_x=round(cx, 1),
                centroid_y=round(cy, 1),
                bbox_x=int(bx),
                bbox_y=int(by),
                bbox_w=int(bw),
                bbox_h=int(bh),
                area_px=round(area_px, 1),
                length_mm=round(length_mm, 3),
                width_min_feret_mm=round(width_min_feret_mm, 3),
                width_perp_mm=round(width_perp_mm, 3),
                area_mm2=round(area_mm2, 3),
                perimeter_mm=round(perimeter_mm, 3),
                aspect_ratio=round(aspect_ratio, 3),
                circularity=round(circularity, 3),
                equiv_diameter_mm=round(equiv_diam_mm, 3),
                major_axis_mm=round(major_mm, 3),
                minor_axis_mm=round(minor_mm, 3),
                eccentricity=round(eccentricity, 3),
                solidity=round(solidity, 3),
                orientation_deg=round(orientation_deg, 1),
                crown_width_mm=round(crown_w_mm, 3),
                tip_width_mm=round(tip_w_mm, 3),
                taper_ratio=round(taper_ratio, 3),
                crown_dent_index_pct=round(dent_idx_pct, 2),
                embryo_area_mm2=round(emb_area, 3),
                endosperm_area_mm2=round(endo_area, 3),
                ekr_pct=round(ekr_pct, 2),
                embryo_length_mm=round(emb_len, 3),
                embryo_width_mm=round(emb_wid, 3),
                rgb_R=round(r_mean, 1),
                rgb_G=round(g_mean, 1),
                rgb_B=round(b_mean, 1),
                rgb_R_sd=round(r_sd, 1),
                rgb_G_sd=round(g_sd, 1),
                rgb_B_sd=round(b_sd, 1),
                endo_R=round(endo_r, 1),
                endo_G=round(endo_g, 1),
                endo_B=round(endo_b, 1),
                yellow_index=round(yellow_idx, 2),
                rgb_hex=rgb_hex,
                color_L=round(c_L, 2),
                color_a=round(c_a, 2),
                color_b=round(c_b, 2),
                feret_p1=(round(p1[0], 1), round(p1[1], 1)),
                feret_p2=(round(p2[0], 1), round(p2[1], 1)),
                perp_p1=(round(q1[0], 1), round(q1[1], 1)),
                perp_p2=(round(q2[0], 1), round(q2[1], 1)),
                contour_xy=approx,
                embryo_contour_xy=emb_pts,
            )
        )

    valid_areas = [r.area_mm2 for r in raw_records if r.status == "valid"]
    if len(valid_areas) >= 5:
        q25, q75 = np.percentile(valid_areas, [25, 75])
        iqr = max(q75 - q25, 0.15 * float(np.median(valid_areas)))
        low_bound = max(0.0, q25 - config.area_iqr_factor * iqr)
        high_bound = q75 + config.area_iqr_factor * iqr
        for r in raw_records:
            if r.status != "valid":
                continue
            if r.solidity < config.solidity_min_valid:
                r.status = "anomaly_shape"
            elif r.area_mm2 < low_bound or r.area_mm2 > high_bound:
                r.status = "anomaly_size"

    return raw_records


def summarize_kernels(kernels: List[KernelRecord], valid_only: bool = True) -> pd.DataFrame:
    subset = [k for k in kernels if (k.status == "valid" or not valid_only)]
    if not subset:
        return pd.DataFrame(columns=["Trait", "N", "Mean", "SD", "CV_pct", "Median", "Q25", "Q75", "Min", "Max"])
    df = pd.DataFrame([k.to_flat_dict() for k in subset])
    rows = []
    for col in TRAIT_COLUMNS:
        vals = df[col].dropna().to_numpy(dtype=float)
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        cv_v = (sd_v / abs(mean_v) * 100.0) if abs(mean_v) > 1e-9 else 0.0
        rows.append(
            {
                "Trait": col,
                "N": int(len(vals)),
                "Mean": round(mean_v, 3),
                "SD": round(sd_v, 3),
                "CV_pct": round(cv_v, 2),
                "Median": round(float(np.median(vals)), 3),
                "Q25": round(float(np.percentile(vals, 25)), 3),
                "Q75": round(float(np.percentile(vals, 75)), 3),
                "Min": round(float(np.min(vals)), 3),
                "Max": round(float(np.max(vals)), 3),
            }
        )
    return pd.DataFrame(rows)


def render_qc_overlays(image_bgr: np.ndarray, result: SampleAnalysisResult, out_dir: str | Path) -> Dict[str, str]:
    """Save v0.0.1 QC overlays including the new Embryo vs. Endosperm EKR visualization."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = Path(result.image_path).stem

    p_mask = str(out_path / f"{stem}_01_mask.png")
    cv2.imwrite(p_mask, result.mask_binary)

    # 2. Numbered + Embryo EKR Overlay (v0.0.1 Flagship Visual)
    img_emb = image_bgr.copy()
    overlay_fill = image_bgr.copy()
    for k in result.kernels:
        pts = np.array(k.contour_xy, dtype=np.int32)
        color = (70, 225, 110) if k.status == "valid" else (50, 70, 240)
        if len(pts) >= 3:
            cv2.polylines(img_emb, [pts], True, color, 2, cv2.LINE_AA)
        if k.embryo_contour_xy and len(k.embryo_contour_xy) >= 3:
            epts = np.array(k.embryo_contour_xy, dtype=np.int32)
            cv2.fillPoly(overlay_fill, [epts], (255, 220, 40))  # translucent cyan fill
            cv2.polylines(img_emb, [epts], True, (255, 240, 80), 2, cv2.LINE_AA)
    img_emb = cv2.addWeighted(overlay_fill, 0.30, img_emb, 0.70, 0)

    for k in result.kernels:
        # Draw kernel ID + EKR %
        cx, cy = int(k.centroid_x), int(k.centroid_y)
        label_top = k.kernel_id
        label_sub = f"EKR:{k.ekr_pct:.0f}%" if k.ekr_pct > 0 else "N/A"
        for text, dy, fscale, col in [
            (label_top, -4, 0.44, (255, 255, 255)),
            (label_sub, 12, 0.36, (255, 248, 150)),
        ]:
            cv2.putText(img_emb, text, (cx - 20, cy + dy), cv2.FONT_HERSHEY_SIMPLEX, fscale, (10, 15, 25), 3, cv2.LINE_AA)
            cv2.putText(img_emb, text, (cx - 20, cy + dy), cv2.FONT_HERSHEY_SIMPLEX, fscale, col, 1, cv2.LINE_AA)
    p_emb = str(out_path / f"{stem}_02_embryo_ekr.png")
    cv2.imwrite(p_emb, img_emb)

    # 3. Feret length/width vectors
    img_meas = image_bgr.copy()
    for k in result.kernels:
        if k.status != "valid":
            continue
        pts = np.array(k.contour_xy, dtype=np.int32)
        if len(pts) >= 3:
            cv2.polylines(img_meas, [pts], True, (220, 240, 255), 1, cv2.LINE_AA)
        cv2.line(img_meas, (int(k.feret_p1[0]), int(k.feret_p1[1])), (int(k.feret_p2[0]), int(k.feret_p2[1])), (255, 230, 0), 2, cv2.LINE_AA)
        cv2.line(img_meas, (int(k.perp_p1[0]), int(k.perp_p1[1])), (int(k.perp_p2[0]), int(k.perp_p2[1])), (230, 60, 245), 2, cv2.LINE_AA)
    p_meas = str(out_path / f"{stem}_03_measurements.png")
    cv2.imwrite(p_meas, img_meas)

    return {"mask": p_mask, "embryo_ekr": p_emb, "measurements": p_meas}


def render_v02_showcase_plot(result: SampleAnalysisResult, out_png: str | Path) -> str:
    """Generate a 2x2 v0.0.1 flagship trait plot (EKR%, Taper Ratio, Dent Index, EKR vs Area)."""
    valid = [k for k in result.kernels if k.status == "valid"]
    df = pd.DataFrame([k.to_flat_dict() for k in valid]) if valid else pd.DataFrame(columns=TRAIT_COLUMNS)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), dpi=170)
    fig.patch.set_facecolor("#ffffff")

    hist_specs = [
        (axes[0, 0], "ekr_pct", "Embryo-to-Kernel Area Ratio (EKR, %)", "#0284c7"),
        (axes[0, 1], "taper_ratio", "Wedge Taper Ratio (Crown / Tip Width)", "#d97706"),
        (axes[1, 0], "crown_dent_index_pct", "Crown Dent Concavity Index (%)", "#7c3aed"),
    ]
    for ax, col, title, color in hist_specs:
        if len(df) > 0:
            vals = df[col].to_numpy(dtype=float)
            ax.hist(vals, bins=min(12, max(6, len(vals) // 3)), color=color, alpha=0.82, edgecolor="#ffffff")
            mv = float(np.mean(vals))
            sv = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ax.axvline(mv, color="#0f172a", linestyle="--", linewidth=1.4, label=f"Mean = {mv:.2f} ± {sv:.2f}")
            ax.legend(frameon=False, fontsize=8.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a")
        ax.set_ylabel("Kernel Count", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel 4: Embryo Area vs Total Kernel Area scatter
    ax4 = axes[1, 1]
    if len(df) > 0:
        sc = ax4.scatter(df["area_mm2"], df["embryo_area_mm2"], c=df["ekr_pct"], cmap="viridis", s=46, edgecolors="#0f172a", linewidths=0.5)
        cbar = fig.colorbar(sc, ax=ax4, pad=0.02)
        cbar.set_label("EKR (%)", fontsize=8.5)
    ax4.set_title("Embryo Area vs. Kernel 2D Area", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax4.set_xlabel("Total Kernel Area (mm²)", fontsize=9)
    ax4.set_ylabel("Embryo Area (mm²)", fontsize=9)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.grid(linestyle=":", alpha=0.4)

    fig.suptitle(
        f"Maize Kernel Vision v0.0.1 — Sub-Structure & Asymmetric Shape Traits ({result.config.sample_id}, n={len(valid)})",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = str(out_png)
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    return out_png


def analyze_image(image_path: str | Path, config: Optional[AnalysisConfig] = None) -> SampleAnalysisResult:
    cfg = config or AnalysisConfig()
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")

    px_per_mm = cfg.px_per_mm
    cal_source = "manual"
    rectified_bgr = None

    if cfg.use_aruco_calibration:
        warped, det_scale, src_tag = rectify_and_calibrate_board(
            img_bgr,
            marker_mm=cfg.aruco_marker_mm,
            board_outer_span_mm=cfg.board_outer_span_mm,
            target_px_per_mm=cfg.rectified_px_per_mm,
        )
        if det_scale is not None:
            img_bgr = warped
            rectified_bgr = warped
            px_per_mm = det_scale
            cal_source = src_tag

    h, w = img_bgr.shape[:2]
    binary = segment_foreground(img_bgr, cfg)
    label_map = separate_instances(img_bgr, binary, cfg)
    kernels = extract_kernel_records(img_bgr, label_map, px_per_mm, cfg)
    summary_df = summarize_kernels(kernels, valid_only=True)

    total = len(kernels)
    valid_n = sum(1 for k in kernels if k.status == "valid")
    ekr_vals = [k.ekr_pct for k in kernels if k.status == "valid" and k.ekr_pct > 0]
    qc_metrics = {
        "sample_id": cfg.sample_id,
        "accession": cfg.accession,
        "replicate": cfg.replicate,
        "image_file": Path(image_path).name,
        "image_resolution": f"{w}x{h}",
        "px_per_mm": round(px_per_mm, 3),
        "calibration_source": cal_source,
        "total_detected": total,
        "valid_kernels": valid_n,
        "anomaly_kernels": total - valid_n,
        "valid_rate_pct": round((valid_n / total * 100.0) if total > 0 else 0.0, 2),
        "embryo_detected_count": len(ekr_vals),
        "mean_ekr_pct": round(float(np.mean(ekr_vals)), 2) if ekr_vals else 0.0,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    return SampleAnalysisResult(
        image_path=str(image_path),
        image_width=w,
        image_height=h,
        px_per_mm=px_per_mm,
        calibration_source=cal_source,
        config=cfg,
        kernels=kernels,
        summary_df=summary_df,
        qc_metrics=qc_metrics,
        mask_binary=binary,
        label_map=label_map,
        rectified_bgr=rectified_bgr,
    )


def analyze_batch(
    image_paths: List[str | Path],
    base_config: Optional[AnalysisConfig] = None,
    metadata_map: Optional[Dict[str, Dict[str, str]]] = None,
) -> List[SampleAnalysisResult]:
    results: List[SampleAnalysisResult] = []
    for idx, p in enumerate(image_paths, start=1):
        p_path = Path(p)
        meta = (metadata_map or {}).get(p_path.name, {})
        cfg = AnalysisConfig(**asdict(base_config)) if base_config else AnalysisConfig()
        cfg.sample_id = meta.get("sample_id", p_path.stem)
        cfg.accession = meta.get("accession", f"ACC_{idx:03d}")
        cfg.replicate = meta.get("replicate", "Rep1")
        results.append(analyze_image(p_path, cfg))
    return results


def export_gwas_matrix(results: List[SampleAnalysisResult]) -> pd.DataFrame:
    all_rows = [k.to_flat_dict() for res in results for k in res.kernels if k.status == "valid"]
    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    agg = df.groupby(["accession", "sample_id", "replicate"], as_index=False)[TRAIT_COLUMNS].mean()
    counts = df.groupby(["accession", "sample_id", "replicate"], as_index=False)["kernel_id"].count()
    counts = counts.rename(columns={"kernel_id": "n_valid_kernels"})
    out = pd.merge(counts, agg, on=["accession", "sample_id", "replicate"])
    for col in TRAIT_COLUMNS:
        out[col] = out[col].round(3)
    return out


def export_batch_excel(results: List[SampleAnalysisResult], excel_path: str | Path) -> str:
    per_kernel = pd.DataFrame([k.to_flat_dict() for r in results for k in r.kernels])
    summaries = []
    for r in results:
        sdf = r.summary_df.copy()
        sdf.insert(0, "Sample_ID", r.config.sample_id)
        sdf.insert(1, "Accession", r.config.accession)
        summaries.append(sdf)
    summary_all = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    gwas_df = export_gwas_matrix(results)
    meta_df = pd.DataFrame([r.qc_metrics for r in results])

    excel_path = str(excel_path)
    Path(excel_path).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        per_kernel.to_excel(writer, sheet_name="Per_Kernel_Data", index=False)
        summary_all.to_excel(writer, sheet_name="Sample_Summary", index=False)
        gwas_df.to_excel(writer, sheet_name="GWAS_Ready_Matrix", index=False)
        meta_df.to_excel(writer, sheet_name="Run_Metadata", index=False)
    return excel_path


def render_rgb_annotated_image(
    image_bgr: np.ndarray,
    kernels: List[KernelRecord],
    out_png: str | Path,
    title: str = "",
) -> str:
    """Render publication-grade annotated image with contours, embryo mask, ID, length, and RGB swatch."""
    vis = image_bgr.copy()
    fill_layer = image_bgr.copy()
    h, w = vis.shape[:2]

    for k in kernels:
        pts = np.array(k.contour_xy, dtype=np.int32)
        col = (70, 225, 110) if k.status == "valid" else (50, 70, 240)
        if len(pts) >= 3:
            cv2.polylines(vis, [pts], True, col, 2, cv2.LINE_AA)
        if k.embryo_contour_xy and len(k.embryo_contour_xy) >= 3:
            epts = np.array(k.embryo_contour_xy, dtype=np.int32)
            cv2.fillPoly(fill_layer, [epts], (255, 220, 40))
            cv2.polylines(vis, [epts], True, (255, 240, 80), 1, cv2.LINE_AA)
    vis = cv2.addWeighted(fill_layer, 0.25, vis, 0.75, 0)

    for k in kernels:
        cx, cy = int(round(k.centroid_x)), int(round(k.centroid_y))
        # Draw real RGB swatch circle next to ID
        swatch_bgr = (int(round(k.rgb_B)), int(round(k.rgb_G)), int(round(k.rgb_R)))
        cv2.circle(vis, (cx - 24, cy - 12), 6, swatch_bgr, -1, cv2.LINE_AA)
        cv2.circle(vis, (cx - 24, cy - 12), 6, (255, 255, 255), 1, cv2.LINE_AA)

        lbl1 = f"{k.kernel_id}"
        lbl2 = f"{int(round(k.rgb_R))},{int(round(k.rgb_G))},{int(round(k.rgb_B))}"
        for text, dx, dy, fs, tc in [
            (lbl1, -14, -8, 0.42, (255, 255, 255)),
            (lbl2, -28, 10, 0.34, (235, 245, 255)),
        ]:
            cv2.putText(vis, text, (cx + dx, cy + dy), cv2.FONT_HERSHEY_SIMPLEX, fs, (10, 15, 25), 3, cv2.LINE_AA)
            cv2.putText(vis, text, (cx + dx, cy + dy), cv2.FONT_HERSHEY_SIMPLEX, fs, tc, 1, cv2.LINE_AA)

    if title:
        cv2.rectangle(vis, (0, 0), (w, 34), (15, 23, 42), -1)
        cv2.putText(vis, title, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 250, 252), 1, cv2.LINE_AA)

    out_png = str(out_png)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_png, vis)
    return out_png


# Backwards-compatible alias for Streamlit GUI
render_distribution_plot = render_v02_showcase_plot
