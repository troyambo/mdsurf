"""Trajectory processing, time windows, and adsorption calculations."""

from dataclasses import dataclass, field
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from tqdm import tqdm

from .clustering import classify_frame, cluster_aggregates
from .geometry import interpolate_surface, surface_area_nm2, surface_normals
from .models import (
    AggregateRecord, AnalysisConfig, AnalysisResult, FrameMembership, FrameMetrics, WindowResult,
)


@dataclass(slots=True)
class _WindowAccumulator:
    upper_sum: np.ndarray
    lower_sum: np.ndarray
    upper_valid: np.ndarray
    lower_valid: np.ndarray
    n_frames: int = 0
    n_upper: int = 0
    n_lower: int = 0
    upper_areas: list[float] = field(default_factory=list)
    lower_areas: list[float] = field(default_factory=list)
    upper_adsorptions: list[float] = field(default_factory=list)
    lower_adsorptions: list[float] = field(default_factory=list)
    n_micelles: int = 0
    n_micellar_molecules: int = 0


def _finite_mean(values: list[float]) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if len(finite) else float("nan")


def _smoothing_sigma(config: AnalysisConfig, box_nm: np.ndarray) -> float | tuple[float, float]:
    """Convert a physical Gaussian width to grid cells (Y, X)."""
    if config.smoothing_width_nm is None:
        return config.smoothing_sigma
    spacing = box_nm[:2] / (config.grid_size - 1)
    return (config.smoothing_width_nm / spacing[1],
            config.smoothing_width_nm / spacing[0])


def _validate_box(dimensions: np.ndarray, reference_angstrom: np.ndarray | None) -> np.ndarray:
    dims = np.asarray(dimensions, dtype=float)
    if dims.shape != (6,) or not np.all(np.isfinite(dims)) or np.any(dims[:3] <= 0):
        raise ValueError("trajectory requires finite, positive box dimensions")
    if not np.allclose(dims[3:], 90.0, atol=1e-3):
        raise ValueError("only orthorhombic simulation boxes (90-degree angles) are supported")
    if reference_angstrom is not None and not np.allclose(
        dims[:3], reference_angstrom[:3], rtol=1e-5, atol=1e-3
    ):
        raise ValueError("variable box dimensions are not supported in this version")
    return dims


def _average(sum_grid: np.ndarray, count_grid: np.ndarray) -> np.ndarray:
    return np.divide(
        sum_grid,
        count_grid,
        out=np.full(sum_grid.shape, np.nan, dtype=float),
        where=count_grid > 0,
    )


def _window_index(elapsed_ns: float, window_ns: float) -> int:
    ratio = elapsed_ns / window_ns
    if np.isclose(ratio, round(ratio), rtol=0, atol=1e-9):
        ratio = float(round(ratio))
    return int(np.floor(ratio))


def _window_complete(index: int, window_ns: float, sampled_end_ns: float) -> bool:
    return sampled_end_ns >= (index + 1) * window_ns - 1e-7


def _residue_centers_nm(
    positions_angstrom: np.ndarray,
    masses: np.ndarray,
    atom_resindices: np.ndarray,
    anchor_indices: np.ndarray,
    box_angstrom: np.ndarray,
) -> np.ndarray:
    """Mass centers of compact residues reconstructed across XY boundaries.

    Every atom is moved to the closest XY image of its residue's first atom.
    Residues wider than half the box cannot be reconstructed unambiguously by
    this bond-free method and are rejected. Z periodicity is not supported.
    """
    positions = np.asarray(positions_angstrom, dtype=np.float64)
    n_residues = len(anchor_indices)
    if not np.all(np.isfinite(positions)):
        raise ValueError("atom coordinates contain non-finite values")
    if np.any(positions[:, 2] < -1e-4) or np.any(positions[:, 2] > box_angstrom[2] + 1e-4):
        raise ValueError("atoms outside the Z box: periodic Z layer handling is unsupported")

    anchors = positions[anchor_indices[atom_resindices], :2]
    delta_xy = positions[:, :2] - anchors
    delta_xy -= box_angstrom[:2] * np.rint(delta_xy / box_angstrom[:2])
    whole_xy = anchors + delta_xy

    minima = np.full((n_residues, 3), np.inf)
    maxima = np.full((n_residues, 3), -np.inf)
    whole = np.column_stack((whole_xy, positions[:, 2]))
    np.minimum.at(minima, atom_resindices, whole)
    np.maximum.at(maxima, atom_resindices, whole)
    spans = maxima - minima
    ambiguous_xy = np.flatnonzero(np.any(spans[:, :2] >= box_angstrom[:2] / 2, axis=1))
    if len(ambiguous_xy):
        raise ValueError(
            f"residue index {ambiguous_xy[0]} spans half the XY box; "
            "provide whole molecules or bond-based unwrapping"
        )
    if np.any(spans[:, 2] > box_angstrom[2] / 2):
        raise ValueError("a residue crosses the periodic Z boundary, which is unsupported")

    residue_masses = np.bincount(atom_resindices, weights=masses, minlength=n_residues)
    centers = np.column_stack([
        np.bincount(atom_resindices, weights=masses * whole[:, axis], minlength=n_residues)
        / residue_masses
        for axis in range(3)
    ])
    centers[:, :2] = np.mod(centers[:, :2], box_angstrom[:2])
    return centers * 0.1


def analyze(
    topology: str | Path,
    trajectory: str | Path,
    config: AnalysisConfig | None = None,
    *,
    progress: bool = False,
) -> AnalysisResult:
    """Analyze a surfactant-only GRO/XTC trajectory.

    No files are written. Frame times in results are relative to the first
    trajectory frame. The full per-frame membership history is kept in memory;
    call ``result.write_report(path)`` to export it. Set ``progress=True`` to
    display frame progress on stderr (COM and surface processing share a pass).
    Split molecules are reconstructed in XY if they are shorter than half the
    box; periodic Z crossings are explicitly unsupported.
    """
    config = config if config is not None else AnalysisConfig()
    top, traj = Path(topology).expanduser().resolve(), Path(trajectory).expanduser().resolve()
    for path in (top, traj):
        if not path.is_file():
            raise FileNotFoundError(f"input file not found: {path}")
    try:
        universe = mda.Universe(str(top), str(traj))
    except Exception as exc:
        raise ValueError(f"cannot open topology/trajectory pair: {exc}") from exc
    if len(universe.residues) == 0 or len(universe.trajectory) == 0:
        raise ValueError("trajectory must contain at least one frame and one residue")
    try:
        masses = universe.atoms.masses
    except mda.exceptions.NoDataError as exc:
        raise ValueError("topology has no atom masses; molecular COM cannot be calculated") from exc
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("all atoms need positive finite masses for molecular COM")

    first = universe.trajectory[0]
    initial_box = _validate_box(first.dimensions, None)
    box_nm = initial_box[:3] * 0.1
    x = np.linspace(0.0, box_nm[0], config.grid_size)
    y = np.linspace(0.0, box_nm[1], config.grid_size)
    grid_x, grid_y = np.meshgrid(x, y)
    origin_ns = float(first.time / 1000.0)
    if not np.isfinite(origin_ns):
        raise ValueError("frame time is not finite")
    resids = np.asarray(universe.residues.resids).copy()
    residue_indices = np.arange(len(resids), dtype=np.int32)
    atom_resindices = np.asarray(universe.atoms.resindices, dtype=np.int32)
    anchor_indices = np.array([r.atoms.indices[0] for r in universe.residues], dtype=np.int32)
    window_data: dict[int, _WindowAccumulator] = {}
    memberships: list[FrameMembership] = []
    frame_metrics: list[FrameMetrics] = []
    aggregates: list[AggregateRecord] = []
    times: list[float] = []
    smoothing_sigma = _smoothing_sigma(config, box_nm)

    frames = tqdm(
        universe.trajectory,
        total=len(universe.trajectory),
        desc="COM, clusters and surfaces",
        unit="frame",
        disable=not progress,
    )
    for frame_index, ts in enumerate(frames):
        _validate_box(ts.dimensions, initial_box)
        elapsed_ns = float(ts.time / 1000.0 - origin_ns)
        if not np.isfinite(elapsed_ns) or elapsed_ns < -1e-9:
            raise ValueError(f"invalid trajectory time at frame {frame_index}")
        if times and elapsed_ns <= times[-1]:
            raise ValueError("trajectory frame times must be strictly increasing")
        times.append(elapsed_ns)
        window_index = _window_index(elapsed_ns, config.window_ns)
        if window_index not in window_data:
            window_data[window_index] = _WindowAccumulator(
                np.zeros_like(grid_x), np.zeros_like(grid_x),
                np.zeros(grid_x.shape, dtype=np.int32),
                np.zeros(grid_x.shape, dtype=np.int32),
            )
        acc = window_data[window_index]
        try:
            positions = _residue_centers_nm(
                universe.atoms.positions, masses, atom_resindices, anchor_indices,
                initial_box[:3],
            )
        except ValueError as exc:
            raise ValueError(f"cannot calculate residue COM at frame {frame_index}: {exc}") from exc
        if positions.shape != (len(resids), 3):
            raise ValueError("residue COM count differs from topology residue count")
        side, labels, inlier = classify_frame(
            positions, box_nm, config.dbscan_eps_nm, config.dbscan_min_samples
        )
        aggregate_id, aggregate_kind, components = cluster_aggregates(
            positions, box_nm, ~inlier, config.aggregate_cutoff_nm, config.min_micelle_size
        )
        for members in components:
            aggregates.append(AggregateRecord(
                frame_index=frame_index,
                time_ns=elapsed_ns,
                window_index=window_index,
                aggregate_id=int(aggregate_id[members[0]]),
                kind=str(aggregate_kind[members[0]]),
                n_molecules=len(members),
                member_indices=residue_indices[members].copy(),
                member_resids=resids[members].copy(),
            ))
        micelle_count = sum(len(members) >= config.min_micelle_size for members in components)
        micellar_molecules = sum(
            len(members) for members in components if len(members) >= config.min_micelle_size
        )
        monomer_count = sum(len(members) == 1 for members in components)
        subaggregate_count = sum(
            1 < len(members) < config.min_micelle_size for members in components
        )
        memberships.append(
            FrameMembership(
                frame_index, elapsed_ns, window_index, residue_indices, resids,
                positions.astype(np.float32), side, labels, inlier,
                aggregate_id, aggregate_kind,
            )
        )
        acc.n_frames += 1
        acc.n_micelles += micelle_count
        acc.n_micellar_molecules += micellar_molecules
        frame_areas: dict[int, float] = {}
        frame_counts: dict[int, int] = {}
        for value, sum_grid, valid_grid in (
            (1, acc.upper_sum, acc.upper_valid), (0, acc.lower_sum, acc.lower_valid)
        ):
            selected = positions[(side == value) & inlier]
            frame_counts[value] = len(selected)
            if value:
                acc.n_upper += len(selected)
            else:
                acc.n_lower += len(selected)
            surface = interpolate_surface(
                selected, box_nm, grid_x, grid_y, smoothing_sigma
            )
            area = surface_area_nm2(grid_x, grid_y, surface)
            frame_areas[value] = area
            adsorption = len(selected) / area if np.isfinite(area) and area > 0 else float("nan")
            if value:
                acc.upper_areas.append(area)
                acc.upper_adsorptions.append(adsorption)
            else:
                acc.lower_areas.append(area)
                acc.lower_adsorptions.append(adsorption)
            valid = np.isfinite(surface)
            sum_grid[valid] += surface[valid]
            valid_grid[valid] += 1
        frame_metrics.append(FrameMetrics(
            frame_index, elapsed_ns, window_index, frame_counts[1], frame_counts[0],
            frame_areas[1], frame_areas[0],
            acc.upper_adsorptions[-1], acc.lower_adsorptions[-1],
            micelle_count, micellar_molecules, monomer_count, subaggregate_count,
        ))

    sample_interval_ns: float | None = None
    if len(times) >= 2:
        intervals = np.diff(times)
        sample_interval_ns = float(np.median(intervals))
        if not np.allclose(intervals, sample_interval_ns, rtol=1e-4, atol=1e-7):
            raise ValueError("irregular trajectory sampling is not supported")
        if sample_interval_ns > config.window_ns * (1 + 1e-9):
            raise ValueError("window_ns must not be shorter than the sampling interval")

    windows: list[WindowResult] = []
    sampled_end = times[-1] + (sample_interval_ns or 0.0)
    for index, acc in sorted(window_data.items()):
        upper = _average(acc.upper_sum, acc.upper_valid)
        lower = _average(acc.lower_sum, acc.lower_valid)
        area_upper = surface_area_nm2(grid_x, grid_y, upper)
        area_lower = surface_area_nm2(grid_x, grid_y, lower)
        molecules_upper = acc.n_upper / acc.n_frames
        molecules_lower = acc.n_lower / acc.n_frames
        windows.append(
            WindowResult(
                index=index,
                start_ns=index * config.window_ns,
                end_ns=(index + 1) * config.window_ns,
                complete=_window_complete(index, config.window_ns, sampled_end),
                n_frames=acc.n_frames,
                upper_surface_nm=upper,
                lower_surface_nm=lower,
                area_upper_nm2=area_upper,
                area_lower_nm2=area_lower,
                molecules_upper=molecules_upper,
                molecules_lower=molecules_lower,
                adsorption_upper_nm2=(molecules_upper / area_upper if area_upper > 0 else float("nan")),
                adsorption_lower_nm2=(molecules_lower / area_lower if area_lower > 0 else float("nan")),
                area_upper_frame_mean_nm2=_finite_mean(acc.upper_areas),
                area_lower_frame_mean_nm2=_finite_mean(acc.lower_areas),
                adsorption_upper_frame_mean_nm2=_finite_mean(acc.upper_adsorptions),
                adsorption_lower_frame_mean_nm2=_finite_mean(acc.lower_adsorptions),
                valid_area_frames_upper=int(np.isfinite(acc.upper_areas).sum()),
                valid_area_frames_lower=int(np.isfinite(acc.lower_areas).sum()),
                upper_normals=surface_normals(grid_x, grid_y, upper, side="upper"),
                lower_normals=surface_normals(grid_x, grid_y, lower, side="lower"),
                micelles_mean_per_frame=acc.n_micelles / acc.n_frames,
                micellar_molecules_mean=acc.n_micellar_molecules / acc.n_frames,
            )
        )
    return AnalysisResult(
        config, top, traj, box_nm, grid_x, grid_y, origin_ns,
        sample_interval_ns, windows, memberships, frame_metrics, aggregates,
    )
