"""Interpolation, smoothing, and triangulation of periodic height fields"""

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import Delaunay, QhullError


def interpolate_surface(
    points: np.ndarray,
    box: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    smoothing_sigma: float | tuple[float, float],
) -> np.ndarray:
    """Triangulate the COM heights across periodic XY copies"""
    shape = grid_x.shape
    invalid = np.full(shape, np.nan, dtype=np.float64)
    if len(points) < 3 or not np.all(np.isfinite(points)):
        return invalid

    xy = np.mod(points[:, :2], box[:2])
    if np.linalg.matrix_rank(xy - xy[0]) < 2:
        return invalid
    offsets = np.array(
        [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=float
    ) * box[:2]
    tiled_xy = (xy[None, :, :] + offsets[:, None, :]).reshape(-1, 2)
    tiled_z = np.tile(points[:, 2], 9)
    try:
        tri = Delaunay(tiled_xy)
        values = np.asarray(LinearNDInterpolator(tri, tiled_z)(grid_x, grid_y))
    except QhullError:
        return invalid

    return smooth_surface(values, smoothing_sigma)


def smooth_surface(
    surface: np.ndarray, smoothing_sigma: float | tuple[float, float]
) -> np.ndarray:
    """Apply a wrapped Gaussian filter to an interpolated height grid"""
    values = np.asarray(surface, dtype=float)
    if values.ndim != 2 or min(values.shape) < 2:
        raise ValueError("surface must be a two-dimensional grid of at least 2x2")
    # Leave out the duplicate edge before wrapping the filter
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


def surface_area(
    grid_x: np.ndarray, grid_y: np.ndarray, surface: np.ndarray
) -> float:
    """Area of the two triangles in each XY grid cell"""
    if (
        surface.shape != grid_x.shape
        or surface.shape != grid_y.shape
        or min(surface.shape) < 2
        or not np.all(np.isfinite(surface))
    ):
        return float("nan")
    p = np.stack((grid_x, grid_y, surface), axis=-1)
    p00, p10, p01, p11 = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    a = np.linalg.norm(np.cross(p10 - p00, p01 - p00), axis=-1)
    b = np.linalg.norm(np.cross(p01 - p11, p10 - p11), axis=-1)
    return float(0.5 * np.sum(a + b))


def periodic_vertex_areas(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Assign one third of each triangle's area to its three vertices"""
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


def surface_normals(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    surface: np.ndarray,
    *,
    side: str = "upper",
) -> np.ndarray:
    """Vertex normals from the surrounding periodic triangles

    Flip the lower-surface normals toward negative Z. The last row and column
    repeat the first so that the exported grid closes at the periodic seam
    """
    if side not in ("upper", "lower"):
        raise ValueError("side must be 'upper' or 'lower'")
    shape = surface.shape
    invalid = np.full((*shape, 3), np.nan, dtype=float)
    if (
        grid_x.shape != shape or grid_y.shape != shape
        or len(shape) != 2 or min(shape) < 2
        or not np.allclose(surface[0], surface[-1], equal_nan=True)
        or not np.allclose(surface[:, 0], surface[:, -1], equal_nan=True)
    ):
        return invalid

    p = np.stack((grid_x, grid_y, surface), axis=-1)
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
