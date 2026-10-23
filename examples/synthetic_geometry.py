"""Dependency-light geometry example; no research trajectory is needed."""

import numpy as np

from mdsurf import surface_normals
from mdsurf.geometry import surface_area_nm2


x = np.linspace(0., 10., 101)
grid_x, grid_y = np.meshgrid(x, x)
height = 5. + .25 * np.sin(2 * np.pi * grid_x / 10.)
normals = surface_normals(grid_x, grid_y, height, side="upper")
print(f"area: {surface_area_nm2(grid_x, grid_y, height):.3f} nm^2")
print(f"mean normal: {np.nanmean(normals[:-1, :-1], axis=(0, 1))}")
