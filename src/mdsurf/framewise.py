"""Streaming, per-frame reconstruction of two periodic height surfaces."""

from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Iterator

import MDAnalysis as mda
import numpy as np
from scipy.io import netcdf_file

from .analysis import _residue_centers_nm, _validate_box
from .clustering import classify_frame
from .geometry import interpolate_surface, surface_area_nm2, surface_normals


@dataclass(frozen=True)
class FrameConfig:
    smoothing_width_nm: float
    grid_size: int = 100
    dbscan_eps_nm: float = 1.0
    dbscan_min_samples: int = 5
    z_shift_nm: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.smoothing_width_nm) or self.smoothing_width_nm < 0:
            raise ValueError("smoothing_width_nm must be nonnegative and finite")
        if self.grid_size < 3 or self.dbscan_min_samples < 1:
            raise ValueError("grid_size must be >=3 and dbscan_min_samples >=1")
        if not np.isfinite(self.dbscan_eps_nm) or self.dbscan_eps_nm <= 0:
            raise ValueError("dbscan_eps_nm must be positive and finite")
        if not np.isfinite(self.z_shift_nm):
            raise ValueError("z_shift_nm must be finite")


@dataclass
class FrameSurface:
    time_ps: float
    x_nm: np.ndarray
    y_nm: np.ndarray
    box_nm: np.ndarray
    upper_height_nm: np.ndarray
    lower_height_nm: np.ndarray
    upper_normals: np.ndarray
    lower_normals: np.ndarray
    upper_vertex_area_nm2: np.ndarray
    lower_vertex_area_nm2: np.ndarray
    upper_area_nm2: float
    lower_area_nm2: float


def periodic_vertex_areas(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Distribute each triangle's area equally among its periodic vertices."""
    ny, nx = z.shape[0] - 1, z.shape[1] - 1
    p = np.stack((x, y, z), axis=-1)
    a = .5 * np.linalg.norm(np.cross(p[:-1, 1:] - p[:-1, :-1],
                                      p[1:, :-1] - p[:-1, :-1]), axis=-1)
    b = .5 * np.linalg.norm(np.cross(p[1:, :-1] - p[1:, 1:],
                                      p[:-1, 1:] - p[1:, 1:]), axis=-1)
    jj, ii = np.indices((ny, nx))
    weights = np.zeros((ny, nx), dtype=float)
    for area, vertices in ((a, ((0, 0), (0, 1), (1, 0))),
                           (b, ((1, 1), (1, 0), (0, 1)))):
        for dy, dx in vertices:
            np.add.at(weights, ((jj + dy) % ny, (ii + dx) % nx), area / 3)
    return weights


def _reconstruct(centers, box, config, time_ps) -> FrameSurface:
    x = np.linspace(0, box[0], config.grid_size)
    y = np.linspace(0, box[1], config.grid_size)
    gx, gy = np.meshgrid(x, y)
    sigma = (config.smoothing_width_nm / (y[1] - y[0]),
             config.smoothing_width_nm / (x[1] - x[0]))
    side, _, inlier = classify_frame(centers, box, config.dbscan_eps_nm,
                                     config.dbscan_min_samples)
    fields = []
    for number in (0, 1):
        selected = centers[(side == number) & inlier]
        shifted = interpolate_surface(selected, box, gx, gy, sigma)
        area = surface_area_nm2(gx, gy, shifted)
        weights = periodic_vertex_areas(gx, gy, shifted)
        if not np.isfinite(shifted).all():
            raise ValueError(f"surface {number} is incomplete at {time_ps} ps")
        if not np.isclose(weights.sum(), area, rtol=1e-9, atol=1e-6):
            raise ValueError("vertex weights do not sum to area")
        restored = np.mod(shifted - config.z_shift_nm, box[2])
        if np.ptp(restored) > box[2] / 2:
            raise ValueError("surface crosses the Z seam; choose another z_shift_nm")
        fields.append((restored[:-1, :-1], shifted, weights, area))
    fields.sort(key=lambda field: float(np.mean(field[0])))
    lower, upper = fields
    upper_normals = surface_normals(gx, gy, upper[1], side="upper")[:-1, :-1]
    lower_normals = surface_normals(gx, gy, lower[1], side="lower")[:-1, :-1]
    if not np.isfinite(upper_normals).all() or not np.isfinite(lower_normals).all():
        raise ValueError("surface normals are incomplete")
    if np.any(upper[0] <= lower[0]):
        raise ValueError("upper and lower surfaces cross in original Z coordinates")
    return FrameSurface(time_ps, x[:-1], y[:-1], box,
                        upper[0], lower[0], upper_normals, lower_normals,
                        upper[2], lower[2], upper[3], lower[3])


def iter_surfaces(topology: str | Path, trajectory: str | Path, config: FrameConfig,
                  *, stride: int = 1, start_ps: float | None = None,
                  stop_ps: float | None = None) -> Iterator[FrameSurface]:
    """Yield surfaces at absolute trajectory times; stop_ps is exclusive."""
    if stride < 1:
        raise ValueError("stride must be >=1")
    universe = mda.Universe(str(topology), str(trajectory))
    if not len(universe.residues) or not len(universe.trajectory):
        raise ValueError("topology and trajectory must contain residues and frames")
    try:
        masses = np.asarray(universe.atoms.masses)
    except mda.exceptions.NoDataError as exc:
        raise ValueError("topology must provide explicit atom masses") from exc
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("all atom masses must be positive and finite")
    atom_resindices = np.asarray(universe.atoms.resindices, dtype=np.int32)
    anchors = np.array([r.atoms.indices[0] for r in universe.residues], dtype=np.int32)
    reference = _validate_box(universe.trajectory[0].dimensions, None)
    box = reference[:3] * .1
    previous = -np.inf
    for ts in universe.trajectory[::stride]:
        time = float(ts.time)
        if not np.isfinite(time) or time <= previous:
            raise ValueError("frame times must be finite and strictly increasing")
        previous = time
        if start_ps is not None and time < start_ps:
            continue
        if stop_ps is not None and time >= stop_ps:
            break
        _validate_box(ts.dimensions, reference)
        positions = universe.atoms.positions.copy()
        positions[:, 2] = np.mod(positions[:, 2] + config.z_shift_nm * 10,
                                  reference[2])
        centers = _residue_centers_nm(positions, masses, atom_resindices,
                                      anchors, reference[:3])
        yield _reconstruct(centers, box, config, time)


def write_frames_netcdf(frames: Iterator[FrameSurface], output: str | Path) -> Path:
    """Stream frame fields to a NetCDF-3 64-bit-offset file without overwriting."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    iterator = iter(frames)
    try:
        first = next(iterator)
    except StopIteration as exc:
        raise ValueError("no frames selected") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with netcdf_file(str(temporary), "w", version=2) as nc:
            nc.createDimension("frame", None)
            nc.createDimension("y", len(first.y_nm))
            nc.createDimension("x", len(first.x_nm))
            for name, values in (("x_nm", first.x_nm), ("y_nm", first.y_nm)):
                var = nc.createVariable(name, "d", ("x",) if name == "x_nm" else ("y",))
                var[:] = values
                var.units = "nm"
            names = ("upper_height_nm", "lower_height_nm", "upper_nx", "upper_ny",
                     "upper_nz", "lower_nx", "lower_ny", "lower_nz",
                     "upper_vertex_area_nm2", "lower_vertex_area_nm2")
            variables = {name: nc.createVariable(name, "f", ("frame", "y", "x"))
                         for name in names}
            for name, var in variables.items():
                var.units = ("nm" if name.endswith("height_nm") else
                             "nm2" if name.endswith("area_nm2") else "1")
            times = nc.createVariable("time_ps", "d", ("frame",))
            times.units = "ps"
            upper_area = nc.createVariable("upper_area_nm2", "d", ("frame",))
            lower_area = nc.createVariable("lower_area_nm2", "d", ("frame",))
            upper_area.units = lower_area.units = "nm2"
            for index, frame in enumerate(chain((first,), iterator)):
                if not np.array_equal(frame.x_nm, first.x_nm) or not np.array_equal(frame.y_nm, first.y_nm):
                    raise ValueError("XY grid changed between frames")
                times[index] = frame.time_ps
                upper_area[index] = frame.upper_area_nm2
                lower_area[index] = frame.lower_area_nm2
                values = (frame.upper_height_nm, frame.lower_height_nm,
                          *np.moveaxis(frame.upper_normals, -1, 0),
                          *np.moveaxis(frame.lower_normals, -1, 0),
                          frame.upper_vertex_area_nm2, frame.lower_vertex_area_nm2)
                for name, value in zip(names, values):
                    variables[name][index] = value.astype(np.float32)
            nc.box_lx_nm, nc.box_ly_nm, nc.box_lz_nm = first.box_nm
        temporary.replace(output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    return output
