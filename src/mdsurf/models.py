"""Settings and result records for trajectory analysis"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """Window in ns, distances and smoothing width in nm"""

    window: float = 3.0
    dbscan_eps: float = 1.0
    dbscan_min_samples: int = 5
    grid_size: int = 100
    smoothing_width: float = 0.8
    aggregate_cutoff: float = 1.0
    min_micelle_size: int = 5

    def __post_init__(self) -> None:
        if not np.isfinite(self.window) or self.window <= 0:
            raise ValueError("window must be positive and finite")
        if not np.isfinite(self.dbscan_eps) or self.dbscan_eps <= 0:
            raise ValueError("dbscan_eps must be positive and finite")
        if self.dbscan_min_samples < 1:
            raise ValueError("dbscan_min_samples must be at least 1")
        if self.grid_size < 2:
            raise ValueError("grid_size must be at least 2")
        if not np.isfinite(self.smoothing_width) or self.smoothing_width < 0:
            raise ValueError("smoothing_width must be nonnegative and finite")
        if not np.isfinite(self.aggregate_cutoff) or self.aggregate_cutoff <= 0:
            raise ValueError("aggregate_cutoff must be positive and finite")
        if self.min_micelle_size < 2:
            raise ValueError("min_micelle_size must be at least 2")


@dataclass(frozen=True)
class FrameConfig:
    """Distances and smoothing width in nm for individual frames"""

    smoothing_width: float
    grid_size: int = 100
    dbscan_eps: float = 1.0
    dbscan_min_samples: int = 5

    def __post_init__(self) -> None:
        if not np.isfinite(self.smoothing_width) or self.smoothing_width < 0:
            raise ValueError("smoothing_width must be nonnegative and finite")
        if self.grid_size < 3 or self.dbscan_min_samples < 1:
            raise ValueError("grid_size must be >=3 and dbscan_min_samples >=1")
        if not np.isfinite(self.dbscan_eps) or self.dbscan_eps <= 0:
            raise ValueError("dbscan_eps must be positive and finite")


@dataclass
class FrameSurface:
    """One frame: time in ps, lengths in nm, areas in nm²"""

    time: float
    x: np.ndarray
    y: np.ndarray
    box: np.ndarray
    upper_height: np.ndarray
    lower_height: np.ndarray
    upper_normals: np.ndarray
    lower_normals: np.ndarray
    upper_vertex_area: np.ndarray
    lower_vertex_area: np.ndarray
    upper_area: float
    lower_area: float


@dataclass(slots=True)
class FrameMolecules:
    """Molecule positions (nm) and layer assignments for one frame

    Arrays follow topology residue order. ``side`` is 1 for the upper layer,
    0 for the lower. DBSCAN labels are local to each side and frame; ``inlier``
    marks the largest cluster on that side
    """

    frame_index: int
    time: float  # ns relative to the first frame
    window_index: int
    residue_indices: np.ndarray  # Zero-based topology order
    resids: np.ndarray  # Original residue IDs, which need not be unique
    positions: np.ndarray
    side: np.ndarray
    cluster_label: np.ndarray
    inlier: np.ndarray
    aggregate_id: np.ndarray | None = None
    aggregate_kind: np.ndarray | None = None


@dataclass(slots=True)
class Aggregate:
    frame_index: int
    time: float
    window_index: int
    aggregate_id: int
    kind: str
    n_molecules: int
    member_indices: np.ndarray
    member_resids: np.ndarray


@dataclass(slots=True)
class WindowResult:
    """One window: times in ns, heights in nm, areas in nm²"""

    index: int
    start: float
    end: float
    complete: bool
    n_frames: int
    upper_surface: np.ndarray
    lower_surface: np.ndarray
    area_upper: float
    area_lower: float
    molecules_upper: float
    molecules_lower: float
    adsorption_upper: float
    adsorption_lower: float
    area_upper_frame_mean: float = float("nan")
    area_lower_frame_mean: float = float("nan")
    adsorption_upper_frame_mean: float = float("nan")
    adsorption_lower_frame_mean: float = float("nan")
    valid_area_frames_upper: int = 0
    valid_area_frames_lower: int = 0
    upper_normals: np.ndarray | None = None
    lower_normals: np.ndarray | None = None
    micelles_mean_per_frame: float = float("nan")
    micellar_molecules_mean: float = float("nan")


@dataclass(slots=True)
class FrameMetrics:
    """One frame: time in ns, areas in nm², adsorption in molecules/nm²"""

    frame_index: int
    time: float
    window_index: int
    molecules_upper: int
    molecules_lower: int
    area_upper: float
    area_lower: float
    adsorption_upper: float
    adsorption_lower: float
    micelle_count: int = 0
    micellar_molecules: int = 0
    monomer_count: int = 0
    subaggregate_count: int = 0


@dataclass(slots=True)
class AnalysisResult:
    """Results kept in memory until ``write_report`` is called"""

    config: AnalysisConfig
    topology: Path
    trajectory: Path
    box: np.ndarray
    grid_x: np.ndarray
    grid_y: np.ndarray
    time_origin: float
    sample_interval: float | None
    windows: list[WindowResult]
    memberships: list[FrameMolecules]
    frame_metrics: list[FrameMetrics] = field(default_factory=list)
    aggregates: list[Aggregate] = field(default_factory=list)

    def write_report(
        self, output_dir: str | Path, *, progress: bool = False,
    ) -> Path:
        """Save tables, surfaces, and summary plots in ``output_dir``"""
        from .report import write_report

        return write_report(self, output_dir, progress=progress)
