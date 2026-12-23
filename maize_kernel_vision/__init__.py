"""Maize Kernel Vision (v0.0.1) - High-throughput scatter & multi-row mutant comparison phenotyping."""

__version__ = "0.0.1"

from .core import (
    AnalysisConfig,
    KernelRecord,
    SampleAnalysisResult,
    analyze_image,
    analyze_batch,
    export_batch_excel,
    export_gwas_matrix,
    rectify_and_calibrate_board,
)
from .calibration_board import generate_calibration_board
from .row_compare import RowCompareResult, analyze_row_comparison, detect_kernel_roi_auto

__all__ = [
    "__version__",
    "AnalysisConfig",
    "KernelRecord",
    "SampleAnalysisResult",
    "RowCompareResult",
    "analyze_image",
    "analyze_batch",
    "analyze_row_comparison",
    "detect_kernel_roi_auto",
    "export_batch_excel",
    "export_gwas_matrix",
    "rectify_and_calibrate_board",
    "generate_calibration_board",
]
