"""Periodic XY interpolation and area of a height-field surface."""

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import Delaunay, QhullError


def interpolate_surface(
    points_nm: np.ndarray,
    box_nm: np.ndarray,
    grid_x_nm: np.ndarray,
    grid_y_nm: np.ndarray,
    smoothing_sigma: float | tuple[float, float],
) -> np.ndarray:
    """Interpolate a periodic XY height field; return all-NaN if degenerate."""
    shape = grid_x_nm.shape
    invalid = np.full(shape, np.nan, dtype=np.float64)
    if len(points_nm) < 3 or not np.all(np.isfinite(points_nm)):
        return invalid

    xy = np.mod(points_nm[:, :2], box_nm[:2])
    if np.linalg.matrix_rank(xy - xy[0]) < 2:
        return invalid
    offsets = np.array(
        [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=float
    ) * box_nm[:2]
    tiled_xy = (xy[None, :, :] + offsets[:, None, :]).reshape(-1, 2)
    tiled_z = np.tile(points_nm[:, 2], 9)
    try:
        tri = Delaunay(tiled_xy)
        values = np.asarray(LinearNDInterpolator(tri, tiled_z)(grid_x_nm, grid_y_nm))
    except QhullError:
        return invalid

    return smooth_surface(values, smoothing_sigma)


def smooth_surface(
    surface_nm: np.ndarray, smoothing_sigma: float | tuple[float, float]
) -> np.ndarray:
    """Periodically smooth an already interpolated grid without retriangulation."""
    values = np.asarray(surface_nm, dtype=float)
    if values.ndim != 2 or min(values.shape) < 2:
        raise ValueError("surface must be a two-dimensional grid of at least 2x2")
    # The grid includes both 0 and L. Filter only unique periodic samples.
    core = values[:-1, :-1].copy()
    if smoothing_sigma:
        valid = np.isfinite(core)
        numerator = gaussian_filter(np.where(valid, core, 0.0), smoothing_sigma, mode="wrap")
        denominator = gaussian_filter(valid.astype(float), smoothing_sigma, mode="wrap")
        core = np.divide(
            numerator, denominator, out=np.full(core.shape, np.nan), where=denominator > 1e-12
        )
        core[~valid] = np.nan
    periodic = np.empty(values.shape, dtype=float)
    periodic[:-1, :-1] = core
    periodic[-1, :-1] = core[0, :]
    periodic[:-1, -1] = core[:, 0]
    periodic[-1, -1] = core[0, 0]
    return periodic


def surface_area_nm2(
    grid_x_nm: np.ndarray, grid_y_nm: np.ndarray, surface_nm: np.ndarray
) -> float:
    """Sum 3D areas of two triangles per grid cell; incomplete grids are invalid."""
    if (
        surface_nm.shape != grid_x_nm.shape
        or surface_nm.shape != grid_y_nm.shape
        or min(surface_nm.shape) < 2
        or not np.all(np.isfinite(surface_nm))
    ):
        return float("nan")
    p = np.stack((grid_x_nm, grid_y_nm, surface_nm), axis=-1)
    p00, p10, p01, p11 = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    a = np.linalg.norm(np.cross(p10 - p00, p01 - p00), axis=-1)
    b = np.linalg.norm(np.cross(p01 - p11, p10 - p11), axis=-1)
    return float(0.5 * np.sum(a + b))


def surface_normals(
    grid_x_nm: np.ndarray,
    grid_y_nm: np.ndarray,
    surface_nm: np.ndarray,
    *,
    side: str = "upper",
) -> np.ndarray:
    """Area-weighted unit vertex normals of the periodic triangulated surface.

    The upper normals have positive Z; lower normals point in the opposite
    direction. A vertex needs all six incident periodic triangles to be valid.
    The duplicate last row/column exactly repeats the first row/column.
    """
    if side not in ("upper", "lower"):
        raise ValueError("side must be 'upper' or 'lower'")
    shape = surface_nm.shape
    invalid = np.full((*shape, 3), np.nan, dtype=float)
    if (
        grid_x_nm.shape != shape or grid_y_nm.shape != shape
        or len(shape) != 2 or min(shape) < 2
        or not np.allclose(surface_nm[0], surface_nm[-1], equal_nan=True)
        or not np.allclose(surface_nm[:, 0], surface_nm[:, -1], equal_nan=True)
    ):
        return invalid

    p = np.stack((grid_x_nm, grid_y_nm, surface_nm), axis=-1)
    p00, p10, p01, p11 = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    cross_a = np.cross(p10 - p00, p01 - p00)
    cross_b = np.cross(p01 - p11, p10 - p11)
    ny, nx = shape[0] - 1, shape[1] - 1
    jj, ii = np.indices((ny, nx))
    vectors = np.zeros((ny, nx, 3), dtype=float)
    counts = np.zeros((ny, nx), dtype=np.int8)
    for cross, vertices in (
        (cross_a, ((0, 0), (0, 1), (1, 0))),
        (cross_b, ((1, 1), (1, 0), (0, 1))),
    ):
        valid = np.all(np.isfinite(cross), axis=-1)
        for dj, di in vertices:
            y = (jj[valid] + dj) % ny
            x = (ii[valid] + di) % nx
            np.add.at(vectors, (y, x), cross[valid])
            np.add.at(counts, (y, x), 1)
    if side == "lower":
        vectors *= -1
    lengths = np.linalg.norm(vectors, axis=-1)
    core = np.divide(
        vectors, lengths[..., None], out=np.full_like(vectors, np.nan),
        where=(counts == 6)[..., None] & (lengths > 0)[..., None],
    )
    invalid[:-1, :-1] = core
    invalid[-1, :-1] = core[0]
    invalid[:-1, -1] = core[:, 0]
    invalid[-1, -1] = core[0, 0]
    return invalid
