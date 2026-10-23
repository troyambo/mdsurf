import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.io import netcdf_file

from mdsurf.framewise import FrameConfig, _reconstruct, iter_surfaces, write_frames_netcdf


class FramewiseTests(unittest.TestCase):
    def setUp(self):
        xy = np.array([(x, y) for x in np.linspace(.5, 9.5, 8)
                       for y in np.linspace(.5, 9.5, 8)])
        self.points = np.vstack((np.c_[xy, np.full(len(xy), 2.)],
                                 np.c_[xy, np.full(len(xy), 8.)]))
        self.box = np.array([10., 10., 12.])

    def test_flat_surfaces_normals_areas_and_periodic_grid(self):
        frame = _reconstruct(self.points, self.box,
                             FrameConfig(.5, grid_size=17, dbscan_eps_nm=2.), 10.)
        self.assertEqual(frame.upper_height_nm.shape, (16, 16))
        self.assertAlmostEqual(frame.upper_area_nm2, 100., places=5)
        self.assertAlmostEqual(frame.lower_area_nm2, 100., places=5)
        self.assertAlmostEqual(frame.upper_vertex_area_nm2.sum(), 100., places=5)
        self.assertAlmostEqual(frame.lower_vertex_area_nm2.sum(), 100., places=5)
        np.testing.assert_allclose(frame.upper_height_nm, 8., atol=1e-5)
        np.testing.assert_allclose(frame.lower_height_nm, 2., atol=1e-5)
        np.testing.assert_allclose(frame.upper_normals[..., 2], 1., atol=1e-6)
        np.testing.assert_allclose(frame.lower_normals[..., 2], -1., atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(frame.upper_normals, axis=-1), 1.)

    def test_netcdf_roundtrip_and_no_overwrite(self):
        frame = _reconstruct(self.points, self.box,
                             FrameConfig(.5, grid_size=17, dbscan_eps_nm=2.), 20.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frames.nc"
            write_frames_netcdf(iter([frame, frame]), path)
            with netcdf_file(str(path), "r", mmap=False) as nc:
                np.testing.assert_allclose(nc.variables["time_ps"][:], [20., 20.])
                self.assertEqual(nc.variables["upper_nz"].shape, (2, 16, 16))
                self.assertAlmostEqual(float(nc.variables["upper_area_nm2"][0]), 100.)
            with self.assertRaises(FileExistsError):
                write_frames_netcdf(iter([frame]), path)

    def test_z_shift_preserves_original_heights_and_orientation(self):
        shifted = self.points.copy()
        shifted[:, 2] = np.mod(shifted[:, 2] + 6., 12.)
        frame = _reconstruct(shifted, self.box,
                             FrameConfig(.5, grid_size=17, dbscan_eps_nm=2.,
                                         z_shift_nm=6.), 30.)
        np.testing.assert_allclose(frame.upper_height_nm, 8., atol=1e-5)
        np.testing.assert_allclose(frame.lower_height_nm, 2., atol=1e-5)
        self.assertTrue(np.all(frame.upper_normals[..., 2] > 0))
        self.assertTrue(np.all(frame.lower_normals[..., 2] < 0))

    def test_invalid_configuration_and_incomplete_surface(self):
        with self.assertRaises(ValueError):
            FrameConfig(-.1)
        with self.assertRaises(ValueError):
            _reconstruct(self.points[:5], self.box, FrameConfig(.5), 0.)

    def test_stride_and_absolute_time_bounds(self):
        box = np.array([100., 100., 120., 90., 90., 90.])
        trajectory = [SimpleNamespace(time=float(t), dimensions=box)
                      for t in (0, 10, 20, 30, 40)]
        atoms = SimpleNamespace(masses=np.array([12.]),
                                resindices=np.array([0]),
                                positions=np.array([[10., 10., 10.]]))
        residue = SimpleNamespace(atoms=SimpleNamespace(indices=np.array([0])))
        universe = SimpleNamespace(atoms=atoms, residues=[residue],
                                   trajectory=trajectory)
        with patch("mdsurf.framewise.mda.Universe", return_value=universe), \
             patch("mdsurf.framewise._residue_centers_nm", return_value=self.points), \
             patch("mdsurf.framewise._reconstruct", side_effect=lambda c, b, cfg, t: t):
            times = list(iter_surfaces("top", "traj", FrameConfig(.5),
                                       stride=2, start_ps=10, stop_ps=35))
        self.assertEqual(times, [20.])


if __name__ == "__main__":
    unittest.main()
