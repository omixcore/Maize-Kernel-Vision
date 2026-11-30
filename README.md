# Maize Kernel Vision (V0.2)

Upgraded scientific phenotyping suite featuring **Embryo vs. Endosperm Sub-Structure Segmentation (EKR)**, **Maize Asymmetric Shape Descriptors (Taper Ratio & Crown Dent Index)**, and a **Printable A4 ArUco + Color Dual-Calibration Board** with automatic 4-corner perspective homography rectification.

## Quick Start

```bash
pip install -r requirements.txt

# 1. Generate printable A4 ArUco + Color calibration board (300 DPI PDF)
python -m maize_kernel_vision.calibration_board \
  --pdf MaizeKernelVision_A4_Calibration_Board.pdf --bg blue

# 2. Run V0.2 batch phenotyping (add --aruco when using the printed board)
python -m maize_kernel_vision.cli \
  --input sample_data/sample_blue_tray.jpg \
  --output demo_output/ \
  --px-per-mm 11.5
```
