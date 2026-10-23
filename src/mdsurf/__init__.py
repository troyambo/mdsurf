"""Surfactant interfacial surface analysis from MD trajectories."""

from .analysis import analyze
from .convergence import ConvergenceConfig, ConvergenceResult, run_convergence
from .diagnostics import smoothing_diagnostics, write_smoothing_diagnostics
from .geometry import surface_normals
from .framewise import FrameConfig, FrameSurface, iter_surfaces, write_frames_netcdf
from .models import (
    AggregateRecord, AnalysisConfig, AnalysisResult, FrameMembership, FrameMetrics, WindowResult,
)
from .report import write_report

__all__ = [
    "AnalysisConfig",
    "ConvergenceConfig",
    "ConvergenceResult",
    "AggregateRecord",
    "AnalysisResult",
    "FrameMembership",
    "FrameMetrics",
    "WindowResult",
    "analyze",
    "run_convergence",
    "write_report",
    "smoothing_diagnostics",
    "write_smoothing_diagnostics",
    "surface_normals",
    "FrameConfig",
    "FrameSurface",
    "iter_surfaces",
    "write_frames_netcdf",
]
