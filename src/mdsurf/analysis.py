"""Surface reconstruction for individual frames and time windows"""

from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Iterator

import MDAnalysis as mda
import numpy as np
from tqdm import tqdm

from .clustering import classify_frame, cluster_aggregates
from .geometry import interpolate_surface, periodic_vertex_areas, surface_area, surface_normals
from .models import (
    Aggregate, AnalysisConfig, AnalysisResult, FrameConfig, FrameMolecules, FrameMetrics,
    FrameSurface, WindowResult,
)


@dataclass(slots=True)
class _WinSumm:
    upper_sum: np.ndarray
    lower_sum: np.ndarray
    n_frames: int = 0
    n_upper: int = 0
    n_lower: int = 0
    n_micelles: int = 0
    n_micellar_molecules: int = 0


@dataclass(slots=True)
class _FrameData:
    index: int
    time: float
    box: np.ndarray
    grid_x: np.ndarray
    grid_y: np.ndarray
    resids: np.ndarray
    positions: np.ndarray
    side: np.ndarray
    labels: np.ndarray
    inlier: np.ndarray
    lower_surface: np.ndarray
    upper_surface: np.ndarray


def _mean_finite(values: list[float]) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if len(finite) else float("nan")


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


def _window_index(elapsed: float, window: float) -> int:
    ratio = elapsed / window
    if np.isclose(ratio, round(ratio), rtol=0, atol=1e-9):
        ratio = float(round(ratio))
    return int(np.floor(ratio))


def _window_complete(index: int, window: float, sampled_end: float) -> bool:
    return sampled_end >= (index + 1) * window - 1e-7


def _residue_centers(
    positions_angstrom: np.ndarray,
    masses: np.ndarray,
    atom_resindices: np.ndarray,
    anchor_indices: np.ndarray,
    box_angstrom: np.ndarray,
) -> np.ndarray:
    """Mass-weighted centers, joining molecules split across the box edges"""
    positions = np.asarray(positions_angstrom, dtype=np.float64)
    if not np.isfinite(positions).all():
        raise ValueError("atom coordinates contain non-finite values")
    n_residues = len(anchor_indices)
    anchors = positions[anchor_indices[atom_resindices]]
    delta = positions - anchors
    delta -= box_angstrom * np.rint(delta / box_angstrom)
    whole = anchors + delta
    residue_masses = np.bincount(atom_resindices, weights=masses, minlength=n_residues)
    centers = np.column_stack([
        np.bincount(atom_resindices, weights=masses * whole[:, axis], minlength=n_residues)
        / residue_masses
        for axis in range(3)
    ])
    return np.mod(centers, box_angstrom) * 0.1


def _iter_frame_data(
    topology: str | Path,
    trajectory: str | Path,
    config: AnalysisConfig | FrameConfig,
    *,
    stride: int = 1,
    start: float | None = None,
    stop: float | None = None,
    progress: bool = False,
) -> Iterator[_FrameData]:
    top = Path(topology).expanduser().resolve()
    traj = Path(trajectory).expanduser().resolve()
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
        masses = np.asarray(universe.atoms.masses)
    except mda.exceptions.NoDataError as exc:
        raise ValueError("topology has no atom masses; molecular COM cannot be calculated") from exc
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("all atoms need positive finite masses for molecular COM")

    reference = _validate_box(universe.trajectory[0].dimensions, None)
    box = reference[:3] * 0.1
    x = np.linspace(0.0, box[0], config.grid_size)
    y = np.linspace(0.0, box[1], config.grid_size)
    grid_x, grid_y = np.meshgrid(x, y)
    spacing = box[:2] / (config.grid_size - 1)
    sigma = (config.smoothing_width / spacing[1],
             config.smoothing_width / spacing[0])
    resids = np.asarray(universe.residues.resids).copy()
    atom_resindices = np.asarray(universe.atoms.resindices, dtype=np.int32)
    anchors = np.array([r.atoms.indices[0] for r in universe.residues], dtype=np.int32)
    frames = tqdm(
        universe.trajectory[::stride],
        total=(len(universe.trajectory) + stride - 1) // stride,
        desc="COM, clusters and surfaces",
        unit="frame",
        disable=not progress,
    )
    previous_time = -np.inf
    expected_interval: float | None = None
    for index, ts in enumerate(frames):
        time = float(ts.time)
        if not np.isfinite(time) or time <= previous_time:
            raise ValueError(f"invalid trajectory time at frame {index}")
        if isinstance(config, AnalysisConfig) and index > 0:
            interval = (time - previous_time) / 1000.0
            if expected_interval is None:
                expected_interval = interval
                if interval > config.window * (1 + 1e-9):
                    raise ValueError("window must not be shorter than the sampling interval")
            elif not np.isclose(interval, expected_interval, rtol=1e-4, atol=1e-7):
                raise ValueError(f"irregular trajectory sampling at frame {index}")
        previous_time = time
        if start is not None and time < start:
            continue
        if stop is not None and time >= stop:
            break
        _validate_box(ts.dimensions, reference)
        try:
            positions = _residue_centers(
                universe.atoms.positions, masses, atom_resindices, anchors, reference[:3],
            )
        except ValueError as exc:
            raise ValueError(f"cannot calculate residue COM at frame {index}: {exc}") from exc
        side, labels, inlier = classify_frame(
            positions, box, config.dbscan_eps, config.dbscan_min_samples
        )
        for layer in (0, 1):
            selected = positions[(side == layer) & inlier]
            surface = interpolate_surface(selected, box, grid_x, grid_y, sigma)
            if not np.isfinite(surface).all():
                raise ValueError(f"incomplete surface at frame {index}, side {layer}")
            if layer == 0:
                lower_surface = surface
            else:
                upper_surface = surface
        yield _FrameData(
            index, time, box, grid_x, grid_y, resids, positions, side, labels,
            inlier, lower_surface, upper_surface,
        )


def analyze(
    topology: str | Path,
    trajectory: str | Path,
    config: AnalysisConfig | None = None,
    *,
    progress: bool = False,
) -> AnalysisResult:
    """Reconstruct the two monolayers in successive time windows

    Times are relative to the first trajectory frame. This call keeps the
    per-frame membership records in memory and writes nothing; use
    ``result.write_report(path)`` to save them
    """
    config = config if config is not None else AnalysisConfig()
    top, traj = Path(topology).expanduser().resolve(), Path(trajectory).expanduser().resolve()
    frame_stream = _iter_frame_data(top, traj, config, progress=progress)
    first = next(frame_stream)
    box = first.box
    grid_x, grid_y = first.grid_x, first.grid_y
    origin = first.time / 1000.0
    resids = first.resids
    residue_indices = np.arange(len(resids), dtype=np.int32)
    window_data: dict[int, _WinSumm] = {}
    memberships: list[FrameMolecules] = []
    frame_metrics: list[FrameMetrics] = []
    aggregates: list[Aggregate] = []
    times: list[float] = []

    for frame in chain((first,), frame_stream):
        frame_index = frame.index
        elapsed = frame.time / 1000.0 - origin
        times.append(elapsed)
        window_index = _window_index(elapsed, config.window)
        if window_index not in window_data:
            window_data[window_index] = _WinSumm(
                np.zeros_like(grid_x), np.zeros_like(grid_x),
            )
        acc = window_data[window_index]
        positions = frame.positions
        side, labels, inlier = frame.side, frame.labels, frame.inlier
        aggregate_id, aggregate_kind, components = cluster_aggregates(
            positions, box, ~inlier, config.aggregate_cutoff, config.min_micelle_size
        )
        for members in components:
            aggregates.append(Aggregate(
                frame_index=frame_index,
                time=elapsed,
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
            FrameMolecules(
                frame_index, elapsed, window_index, residue_indices, resids,
                positions.astype(np.float32), side, labels, inlier,
                aggregate_id, aggregate_kind,
            )
        )
        acc.n_frames += 1
        acc.n_micelles += micelle_count
        acc.n_micellar_molecules += micellar_molecules
        for value, sum_grid, surface in (
            (1, acc.upper_sum, frame.upper_surface),
            (0, acc.lower_sum, frame.lower_surface),
        ):
            selected = positions[(side == value) & inlier]
            if value:
                acc.n_upper += len(selected)
                upper_count = len(selected)
            else:
                acc.n_lower += len(selected)
                lower_count = len(selected)
            area = surface_area(grid_x, grid_y, surface)
            adsorption = len(selected) / area if np.isfinite(area) and area > 0 else float("nan")
            if value:
                upper_area, upper_adsorption = area, adsorption
            else:
                lower_area, lower_adsorption = area, adsorption
            sum_grid += surface
        frame_metrics.append(FrameMetrics(
            frame_index, elapsed, window_index, upper_count, lower_count,
            upper_area, lower_area, upper_adsorption, lower_adsorption,
            micelle_count, micellar_molecules, monomer_count, subaggregate_count,
        ))

    sample_interval: float | None = None
    if len(times) >= 2:
        intervals = np.diff(times)
        sample_interval = float(np.median(intervals))

    windows: list[WindowResult] = []
    sampled_end = times[-1] + (sample_interval or 0.0)
    for index, acc in sorted(window_data.items()):
        upper = acc.upper_sum / acc.n_frames
        lower = acc.lower_sum / acc.n_frames
        area_upper = surface_area(grid_x, grid_y, upper)
        area_lower = surface_area(grid_x, grid_y, lower)
        molecules_upper = acc.n_upper / acc.n_frames
        molecules_lower = acc.n_lower / acc.n_frames
        window_frames = [f for f in frame_metrics if f.window_index == index]
        frame_areas_upper = [f.area_upper for f in window_frames]
        frame_areas_lower = [f.area_lower for f in window_frames]
        frame_adsorption_upper = [f.adsorption_upper for f in window_frames]
        frame_adsorption_lower = [f.adsorption_lower for f in window_frames]
        windows.append(
            WindowResult(
                index=index,
                start=index * config.window,
                end=(index + 1) * config.window,
                complete=_window_complete(index, config.window, sampled_end),
                n_frames=acc.n_frames,
                upper_surface=upper,
                lower_surface=lower,
                area_upper=area_upper,
                area_lower=area_lower,
                molecules_upper=molecules_upper,
                molecules_lower=molecules_lower,
                adsorption_upper=(molecules_upper / area_upper if area_upper > 0 else float("nan")),
                adsorption_lower=(molecules_lower / area_lower if area_lower > 0 else float("nan")),
                area_upper_frame_mean=_mean_finite(frame_areas_upper),
                area_lower_frame_mean=_mean_finite(frame_areas_lower),
                adsorption_upper_frame_mean=_mean_finite(frame_adsorption_upper),
                adsorption_lower_frame_mean=_mean_finite(frame_adsorption_lower),
                valid_area_frames_upper=int(np.isfinite(frame_areas_upper).sum()),
                valid_area_frames_lower=int(np.isfinite(frame_areas_lower).sum()),
                upper_normals=surface_normals(grid_x, grid_y, upper, side="upper"),
                lower_normals=surface_normals(grid_x, grid_y, lower, side="lower"),
                micelles_mean_per_frame=acc.n_micelles / acc.n_frames,
                micellar_molecules_mean=acc.n_micellar_molecules / acc.n_frames,
            )
        )
    return AnalysisResult(
        config, top, traj, box, grid_x, grid_y, origin,
        sample_interval, windows, memberships, frame_metrics, aggregates,
    )


def iter_surf(
    topology: str | Path,
    trajectory: str | Path,
    config: FrameConfig,
    *,
    stride: int = 1,
    start: float | None = None,
    stop: float | None = None,
) -> Iterator[FrameSurface]:
    """Yield surfaces for selected frames without averaging them in time

    Times are absolute trajectory times in ps. ``stop`` is excluded, and
    ``stride`` counts source frames rather than picoseconds
    """
    if stride < 1:
        raise ValueError("stride must be >=1")
    for frame in _iter_frame_data(
        topology, trajectory, config, stride=stride, start=start, stop=stop
    ):
        box = frame.box
        gx, gy = frame.grid_x, frame.grid_y
        lower, upper = frame.lower_surface, frame.upper_surface
        if np.ptp(lower) > box[2] / 2 or np.ptp(upper) > box[2] / 2:
            raise ValueError("surface spans more than half the Z box; check the Z seam")
        lower_area = surface_area(gx, gy, lower)
        upper_area = surface_area(gx, gy, upper)
        lower_weights = periodic_vertex_areas(gx, gy, lower)
        upper_weights = periodic_vertex_areas(gx, gy, upper)
        lower_normals = surface_normals(gx, gy, lower, side="lower")[:-1, :-1]
        upper_normals = surface_normals(gx, gy, upper, side="upper")[:-1, :-1]
        if not np.isfinite(lower_normals).all() or not np.isfinite(upper_normals).all():
            raise ValueError("surface normals are incomplete")
        if np.any(upper[:-1, :-1] <= lower[:-1, :-1]):
            raise ValueError("upper and lower surfaces cross in original Z coordinates")
        yield FrameSurface(
            frame.time, gx[0, :-1], gy[:-1, 0], box,
            upper[:-1, :-1], lower[:-1, :-1], upper_normals, lower_normals,
            upper_weights, lower_weights, upper_area, lower_area,
        )
