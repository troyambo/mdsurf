import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from mdsurf.geometry import periodic_vertex_areas, surface_area
from mdsurf.models import FrameSurface
from mdsurf.report import write_frames_netcdf


class SurfaceExportTests(unittest.TestCase):
    def test_vertex_weights_and_netcdf(self):
        x, y = np.meshgrid(np.linspace(0, 10, 6), np.linspace(0, 10, 6))
        upper, lower = np.full(x.shape, 7.), np.full(x.shape, 3.)
        weights = periodic_vertex_areas(x, y, upper)
        self.assertAlmostEqual(weights.sum(), 100.)
        curved = 7. + np.sin(2 * np.pi * x / 10) * np.sin(2 * np.pi * y / 10)
        self.assertAlmostEqual(periodic_vertex_areas(x, y, curved).sum(),
                               surface_area(x, y, curved))
        up_normals = np.zeros((*weights.shape, 3))
        up_normals[..., 2] = 1
        lo_normals = -up_normals
        frame = FrameSurface(400., x[0, :-1], y[:-1, 0], np.array([10., 10., 20.]),
                             upper[:-1, :-1], lower[:-1, :-1], up_normals, lo_normals,
                             weights, weights, 100., 100.)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "surfaces.nc"
            write_frames_netcdf(iter([frame]), path)
            with netcdf_file(str(path), "r", mmap=False) as nc:
                self.assertEqual(float(nc.variables["time"][:][0]), 400.)
                self.assertEqual(nc.variables["upper_height"].shape, (1, 5, 5))
                self.assertAlmostEqual(float(nc.variables["lower_nz"][:].mean()), -1.)


if __name__ == "__main__":
    unittest.main()
