"""Printable A4 Dual-Calibration Board (4x ArUco + 8-Patch Color Strip + mm Ruler).

Generates a 300 DPI print-ready A4 PDF and PNG calibration mat for Maize Kernel Vision v0.0.1.
- 4 corner ArUco markers (DICT_4X4_50, IDs 0,1,2,3; 24 mm x 24 mm) enable automatic
  perspective homography rectification and sub-millimeter px/mm calibration.
- 8-patch color reference strip enables cross-batch CIE-Lab color normalization.
- 100 mm millimeter ruler provides a visual scale sanity check.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Reference color patches (Name, RGB tuple)
COLOR_PATCHES = [
    ("White", (245, 245, 245)),
    ("Gray50", (128, 128, 128)),
    ("Black", (28, 28, 28)),
    ("Yellow", (232, 188, 52)),
    ("Orange", (218, 130, 38)),
    ("Red", (175, 45, 42)),
    ("Purple", (88, 42, 102)),
    ("BlueRef", (45, 92, 168)),
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def generate_aruco_marker_rgb(marker_id: int, side_px: int) -> np.ndarray:
    """Render a crisp 4x4 ArUco marker as an RGB numpy array."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_gray = cv2.aruco.generateImageMarker(aruco_dict, marker_id, side_px)
    return cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2RGB)


def generate_calibration_board(
    out_pdf: str | Path,
    out_png: str | Path | None = None,
    dpi: int = 300,
    bg_mode: str = "blue",  # "blue" | "gray"
) -> Tuple[str, str | None]:
    """Generate a 300 DPI A4 landscape printable calibration board (297 mm x 210 mm)."""
    mm_to_px = dpi / 25.4
    w_mm, h_mm = 297.0, 210.0
    W, H = int(round(w_mm * mm_to_px)), int(round(h_mm * mm_to_px))

    # White outer print margin
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Active background tray color
    tray_rgb = (42, 86, 158) if bg_mode == "blue" else (96, 102, 110)

    # Physical layout (in mm)
    margin = 12.0
    marker_mm = 24.0
    quiet_mm = 3.0
    # Active kernel tray inside markers
    tray_x0_mm = margin + marker_mm + quiet_mm + 4.0
    tray_y0_mm = margin + 10.0
    tray_x1_mm = w_mm - margin - marker_mm - quiet_mm - 4.0
    tray_y1_mm = h_mm - margin - 26.0

    # Draw matte kernel tray rectangle
    draw.rectangle(
        [
            int(tray_x0_mm * mm_to_px),
            int(tray_y0_mm * mm_to_px),
            int(tray_x1_mm * mm_to_px),
            int(tray_y1_mm * mm_to_px),
        ],
        fill=tray_rgb,
        outline=(20, 30, 48),
        width=3,
    )

    # Draw 4 corner ArUco markers (IDs: 0=TL, 1=TR, 2=BR, 3=BL)
    # Outer corner coordinates of markers span exact known physical rectangle:
    # Span X = 297 - 2*12 = 273 mm; Span Y = 210 - 2*12 = 186 mm
    marker_px = int(round(marker_mm * mm_to_px))
    positions_mm = {
        0: (margin, margin),
        1: (w_mm - margin - marker_mm, margin),
        2: (w_mm - margin - marker_mm, h_mm - margin - marker_mm),
        3: (margin, h_mm - margin - marker_mm),
    }
    font_sm = _load_font(int(round(2.8 * mm_to_px)))
    font_md = _load_font(int(round(3.6 * mm_to_px)))
    font_title = _load_font(int(round(3.5 * mm_to_px)))

    for mid, (mx_mm, my_mm) in positions_mm.items():
        mx, my = int(round(mx_mm * mm_to_px)), int(round(my_mm * mm_to_px))
        # Quiet zone border
        q = int(round(quiet_mm * mm_to_px))
        draw.rectangle([mx - q, my - q, mx + marker_px + q, my + marker_px + q], fill=(255, 255, 255))
        m_rgb = generate_aruco_marker_rgb(mid, marker_px)
        canvas.paste(Image.fromarray(m_rgb), (mx, my))
        draw.text((mx, my + marker_px + int(1.0 * mm_to_px)), f"ID:{mid} (24mm)", fill=(30, 41, 59), font=font_sm)

    # Top header text
    header = "MAIZE KERNEL VISION v0.0.1 — A4 DUAL CALIBRATION BOARD (Print at 100% / Actual Size)"
    draw.text((int(tray_x0_mm * mm_to_px), int((margin + 1.5) * mm_to_px)), header, fill=(15, 23, 42), font=font_title)

    # Bottom 8-Patch Color Calibration Strip
    strip_y0 = int(round((tray_y1_mm + 5.0) * mm_to_px))
    patch_h = int(round(13.0 * mm_to_px))
    patch_w = int(round(21.0 * mm_to_px))
    gap_x = int(round(3.5 * mm_to_px))
    start_x = int(round(tray_x0_mm * mm_to_px))

    for idx, (pname, prgb) in enumerate(COLOR_PATCHES):
        px0 = start_x + idx * (patch_w + gap_x)
        draw.rectangle([px0, strip_y0, px0 + patch_w, strip_y0 + patch_h], fill=prgb, outline=(30, 41, 59), width=2)
        draw.text((px0, strip_y0 + patch_h + int(1.0 * mm_to_px)), pname, fill=(51, 65, 85), font=font_sm)

    # Right-side 100 mm visual ruler inside right margin (between ID:1 and ID:2)
    ruler_x_mm = w_mm - margin - marker_mm + 6.0
    ruler_y0_mm = margin + marker_mm + 16.0
    ruler_len_mm = 100.0
    rx = int(round(ruler_x_mm * mm_to_px))
    ry0 = int(round(ruler_y0_mm * mm_to_px))
    ry1 = int(round((ruler_y0_mm + ruler_len_mm) * mm_to_px))
    draw.line([(rx, ry0), (rx, ry1)], fill=(15, 23, 42), width=4)
    for mm in range(0, 101):
        ty = int(round((ruler_y0_mm + mm) * mm_to_px))
        if mm % 10 == 0:
            tick_len = int(round(6.5 * mm_to_px))
            draw.line([(rx, ty), (rx + tick_len, ty)], fill=(15, 23, 42), width=3)
            draw.text((rx + tick_len + int(1.5 * mm_to_px), ty - int(1.8 * mm_to_px)), f"{mm}", fill=(15, 23, 42), font=font_sm)
        elif mm % 5 == 0:
            tick_len = int(round(4.5 * mm_to_px))
            draw.line([(rx, ty), (rx + tick_len, ty)], fill=(51, 65, 85), width=2)
        else:
            tick_len = int(round(2.5 * mm_to_px))
            draw.line([(rx, ty), (rx + tick_len, ty)], fill=(100, 116, 139), width=1)
    draw.text((rx - int(2.0 * mm_to_px), ry1 + int(2.5 * mm_to_px)), "100 mm", fill=(15, 23, 42), font=font_md)

    # Left-side quick instructions
    inst_x = int(round(margin * mm_to_px))
    inst_y = int(round((margin + marker_mm + 18.0) * mm_to_px))
    for line in ["Tray Spec:", "215x150 mm", "ArUco 4x4", "24 mm sq", "Embryo UP", "Single layer"]:
        draw.text((inst_x, inst_y), line, fill=(51, 65, 85), font=font_sm)
        inst_y += int(round(5.5 * mm_to_px))

    out_pdf_str = str(out_pdf)
    Path(out_pdf_str).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_pdf_str, "PDF", resolution=float(dpi))

    out_png_str = None
    if out_png is not None:
        out_png_str = str(out_png)
        Path(out_png_str).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_png_str, "PNG", dpi=(dpi, dpi))

    return out_pdf_str, out_png_str


def main() -> None:
    p = argparse.ArgumentParser(description="Generate printable A4 ArUco + Color calibration board")
    p.add_argument("--pdf", default="MaizeKernelVision_A4_Calibration_Board.pdf", help="Output PDF path")
    p.add_argument("--png", default=None, help="Optional PNG preview path")
    p.add_argument("--bg", default="blue", choices=["blue", "gray"], help="Tray background color")
    p.add_argument("--dpi", type=int, default=300, help="Print DPI (default 300)")
    args = p.parse_args()
    pdf_p, png_p = generate_calibration_board(args.pdf, args.png, dpi=args.dpi, bg_mode=args.bg)
    print(f"[OK] Calibration board saved: PDF={pdf_p}" + (f", PNG={png_p}" if png_p else ""))


if __name__ == "__main__":
    main()
