# Maize Kernel Vision (v0.0.1)

An open-source, high-throughput RGB maize kernel phenotyping suite featuring **Embryo vs. Endosperm Sub-Structure Segmentation (EKR)**, **Asymmetric Shape Descriptors (Taper Ratio & Crown Dent Index)**, **Whole-Kernel & Endosperm-Only RGB/CIELAB Colorimetry**, **Two-Row Mutant Comparison (`Row-Compare`)**, a **Printable A4 ArUco + Color Dual-Calibration Board**, a **Streamlit Batch GUI**, and an automated **Digital Caliper Validation (Bland-Altman / ICC(2,1) / Lin's CCC)** module.

## Workflow

[![Maize Kernel Vision workflow showing image calibration, segmentation and quality control, per-kernel trait measurement, validation, and export](docs/figures/Fig1.png)](docs/figures/Fig1.pdf)

**Figure 1.** Maize Kernel Vision processes scattered or row-arranged kernels and measures 35 traits per kernel. [View the original PDF](docs/figures/Fig1.pdf)

## Installation

```bash
pip install -r requirements.txt
# Or install as an editable package with CLI entry points:
pip install -e .
```

## Quick Start

```bash
# 1. Generate printable A4 ArUco + Color calibration board (300 DPI PDF)
python -m maize_kernel_vision.calibration_board \
  --pdf MaizeKernelVision_A4_Calibration_Board.pdf --bg blue

# 2. Run scatter / batch phenotyping (add --aruco when using the printed board)
python -m maize_kernel_vision.cli \
  --input sample_data/sample_blue_tray.jpg \
  --output demo_output/ \
  --px-per-mm 11.5

# 3. Run two-row mutant comparison (e.g., B73 vs Mutant)
python -m maize_kernel_vision.cli \
  --input sample_data/DSC_0768.jpg \
  --output row_compare_output/ \
  --mode row_compare --row-labels B73,Mutant --px-per-mm 2.32

# 4. Launch the interactive Streamlit batch GUI
streamlit run maize_kernel_vision/app.py

# 5. Generate triplicate caliper validation template & run Bland-Altman / ICC(2,1) evaluation
python -m maize_kernel_vision.validation --create-template caliper_validation_template.xlsx
python -m maize_kernel_vision.validation --input caliper_validation_template.xlsx --output validation_out/
```

## License

MIT License. See [LICENSE](LICENSE) for details.
