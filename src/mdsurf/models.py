"""Public configuration and in-memory results. All coordinates are in nm."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    window_ns: float = 3.0
    dbscan_eps_nm: float = 1.0
    dbscan_min_samples: int = 5
    grid_size: int = 100
    smoothing_sigma: float = 1.5
    smoothing_width_nm: float | None = None
    aggregate_cutoff_nm: float = 1.0
    min_micelle_size: int = 5

    def __post_init__(self) -> None:
        if not np.isfinite(self.window_ns) or self.window_ns <= 0:
            raise ValueError("window_ns must be positive and finite")
        if not np.isfinite(self.dbscan_eps_nm) or self.dbscan_eps_nm <= 0:
            raise ValueError("dbscan_eps_nm must be positive and finite")
        if self.dbscan_min_samples < 1:
            raise ValueError("dbscan_min_samples must be at least 1")
        if self.grid_size < 2:
            raise ValueError("grid_size must be at least 2")
        if not np.isfinite(self.smoothing_sigma) or self.smoothing_sigma < 0:
            raise ValueError("smoothing_sigma must be nonnegative and finite")
        if self.smoothing_width_nm is not None and (
            not np.isfinite(self.smoothing_width_nm) or self.smoothing_width_nm < 0
        ):
            raise ValueError("smoothing_width_nm must be nonnegative and finite")
        if not np.isfinite(self.aggregate_cutoff_nm) or self.aggregate_cutoff_nm <= 0:
            raise ValueError("aggregate_cutoff_nm must be positive and finite")
        if self.min_micelle_size < 2:
            raise ValueError("min_micelle_size must be at least 2")


@dataclass(slots=True)
class FrameMembership:
    """Arrays in topology residue order; side 1=upper, 0=lower.

    The DBSCAN labels are independent for each side and each frame. ``inlier``
    identifies the largest non-noise cluster of that side. A non-inlier with
    label -1 is noise; other non-inliers belong to smaller clusters.
    """

    frame_index: int
    time_ns: float  # Relative to the first trajectory frame.
    window_index: int
    residue_indices: np.ndarray  # Stable, zero-based topology indices.
    resids: np.ndarray  # Original topology resid values; not necessarily unique.
    positions_nm: np.ndarray
    side: np.ndarray
    cluster_label: np.ndarray
    inlier: np.ndarray
    aggregate_id: np.ndarray | None = None
    aggregate_kind: np.ndarray | None = None


@dataclass(slots=True)
class AggregateRecord:
    frame_index: int
    time_ns: float
    window_index: int
    aggregate_id: int
    kind: str
    n_molecules: int
    member_indices: np.ndarray
    member_resids: np.ndarray


@dataclass(slots=True)
class WindowResult:
    index: int
    start_ns: float
    end_ns: float
    complete: bool
    n_frames: int
    upper_surface_nm: np.ndarray
    lower_surface_nm: np.ndarray
    area_upper_nm2: float
    area_lower_nm2: float
    molecules_upper: float
    molecules_lower: float
    adsorption_upper_nm2: float
    adsorption_lower_nm2: float
    area_upper_frame_mean_nm2: float = float("nan")
    area_lower_frame_mean_nm2: float = float("nan")
    adsorption_upper_frame_mean_nm2: float = float("nan")
    adsorption_lower_frame_mean_nm2: float = float("nan")
    valid_area_frames_upper: int = 0
    valid_area_frames_lower: int = 0
    upper_normals: np.ndarray | None = None
    lower_normals: np.ndarray | None = None
    micelles_mean_per_frame: float = float("nan")
    micellar_molecules_mean: float = float("nan")


@dataclass(slots=True)
class FrameMetrics:
    frame_index: int
    time_ns: float
    window_index: int
    molecules_upper: int
    molecules_lower: int
    area_upper_nm2: float
    area_lower_nm2: float
    adsorption_upper_nm2: float
    adsorption_lower_nm2: float
    micelle_count: int = 0
    micellar_molecules: int = 0
    monomer_count: int = 0
    subaggregate_count: int = 0


@dataclass(slots=True)
class AnalysisResult:
    config: AnalysisConfig
    topology: Path
    trajectory: Path
    box_nm: np.ndarray
    grid_x_nm: np.ndarray
    grid_y_nm: np.ndarray
    time_origin_ns: float
    sample_interval_ns: float | None
    windows: list[WindowResult]
    memberships: list[FrameMembership]
    frame_metrics: list[FrameMetrics] = field(default_factory=list)
    aggregates: list[AggregateRecord] = field(default_factory=list)

    def write_report(
        self, output_dir: str | Path, *, progress: bool = False,
        validate_smoothing: bool = False,
    ) -> Path:
        """Write numeric reports and static plots into ``output_dir``."""
        from .report import write_report

        output = write_report(self, output_dir, progress=progress)
        if validate_smoothing:
            from .diagnostics import write_smoothing_diagnostics

            write_smoothing_diagnostics(self, output, progress=progress)
        return output
