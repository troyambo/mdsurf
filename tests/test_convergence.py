import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mdsurf.convergence import (ConvergenceConfig, _select_cutoff, _select_eps,
                                _select_grid, _select_width, _surface_scan,
                                _TrajectoryCache, select_even_frames)
import mdsurf.convergence as convergence_module
from mdsurf.geometry import smooth_surface, surface_area_nm2


class ConvergenceSelectionTests(unittest.TestCase):
    def test_even_frames_are_deterministic(self):
        expected = np.rint(np.linspace(0, 249, 25)).astype(int)
        np.testing.assert_array_equal(select_even_frames(250, 25), expected)
        np.testing.assert_array_equal(select_even_frames(250, 25), expected)

    def test_smallest_stable_eps_and_no_plateau(self):
        cfg = ConvergenceConfig()
        rows = [{"eps_nm": e, "retention_min": .995 if e >= .8 else .98,
                 "transition_p95_to_next": .001 if .8 <= e <= 1.2 else .02}
                for e in cfg.dbscan_eps_nm]
        self.assertEqual(_select_eps(rows, cfg), (.8, True))
        for row in rows: row["transition_p95_to_next"] = .02
        self.assertEqual(_select_eps(rows, cfg), (None, False))

    def test_preferred_and_unstable_aggregate_cutoff(self):
        cfg = ConvergenceConfig()
        rows = []
        for cutoff in cfg.aggregate_cutoff_nm:
            rows.append({"eps_nm": 1., "cutoff_nm": cutoff,
                         "category_change_p95_from_previous": np.nan if cutoff == .6 else .001,
                         "micelle_count_same_fraction_from_previous": np.nan if cutoff == .6 else 1.})
        self.assertEqual(_select_cutoff(rows, 1., cfg), (1., True))
        for row in rows[1:]:
            row["category_change_p95_from_previous"] = .1
            row["micelle_count_same_fraction_from_previous"] = .5
        self.assertEqual(_select_cutoff(rows, 1., cfg), (None, False))

    def test_width_plateau_with_rmse_guard(self):
        cfg = ConvergenceConfig(grid_sizes=(200,), smoothing_widths_nm=(0., .1, .2, .3))
        rows = []
        for width, area, rmse in [(0., 110., .20), (.1, 100., .10), (.2, 101., .102), (.3, 100.5, .101)]:
            rows.append({"grid_size": 200, "width_nm": width,
                         "upper_area_mean_nm2": area, "lower_area_mean_nm2": area,
                         "upper_heldout_rmse_nm": rmse, "lower_heldout_rmse_nm": rmse})
        self.assertEqual(_select_width(rows, cfg), (.1, True))

    def test_grid_uses_framewise_p95(self):
        cfg = ConvergenceConfig(grid_sizes=(50, 100, 200), smoothing_widths_nm=(.5,))
        rows = []
        for grid, factor in [(50, 1.03), (100, 1.01), (200, 1.)]:
            for frame in range(25):
                for side in ("upper", "lower"):
                    rows.append({"grid_size": grid, "width_nm": .5, "frame_index": frame,
                                 "side": side, "area_nm2": 200 * factor,
                                 "adsorption_nm2": 2 / factor,
                                 "normal_angle_mean_deg": 10 + (factor - 1)})
        selected, ok, stats = _select_grid(rows, .5, cfg)
        self.assertTrue(ok); self.assertEqual(selected, 100)
        self.assertGreater(stats[50]["upper_area_relative_error_p95"], .02)


class SurfaceConvergenceTests(unittest.TestCase):
    def test_triangulations_are_reused_across_widths(self):
        rng = np.random.default_rng(7)
        xy = rng.uniform(0, 10, (40, 2))
        one = np.r_[np.c_[xy[:20], np.full(20, 2.)],
                    np.c_[xy[20:], np.full(20, 8.)]]
        cache = _TrajectoryCache(Path("top"), Path("traj"), np.stack((one, one)),
                                 np.array([0., 1.]), np.array([10., 10., 10.]),
                                 np.arange(40), 0., 1.)
        side = np.r_[np.zeros(20, dtype=np.int8), np.ones(20, dtype=np.int8)]
        classifications = [(side, np.zeros(40, dtype=np.int32), np.ones(40, dtype=bool))] * 2
        cfg = ConvergenceConfig(grid_sizes=(10, 15), smoothing_widths_nm=(0., .2, .4),
                                sample_frames=2)
        original = convergence_module.interpolate_surface
        with patch.object(convergence_module, "interpolate_surface", wraps=original) as mocked:
            _surface_scan(cache, classifications, cfg, np.array([0, 1]))
        # 2 frames x 2 layers x 2 grids, plus one training fit at the finest grid.
        self.assertEqual(mocked.call_count, 12)

    def test_flat_surface_area_is_smoothing_invariant(self):
        x = np.linspace(0, 10, 51); gx, gy = np.meshgrid(x, x)
        surface = np.full_like(gx, 3.)
        for sigma in (0, .5, 2., 5.):
            filtered = smooth_surface(surface, sigma)
            self.assertAlmostEqual(surface_area_nm2(gx, gy, filtered), 100., places=10)
            np.testing.assert_allclose(filtered[0], filtered[-1])
            np.testing.assert_allclose(filtered[:, 0], filtered[:, -1])

    def test_periodic_wave_converges_with_grid(self):
        exact = None
        errors = []
        for n in (25, 50, 100, 200):
            x = np.linspace(0, 10, n); gx, gy = np.meshgrid(x, x)
            z = .5 * np.sin(2*np.pi*gx/10) * np.cos(2*np.pi*gy/10)
            area = surface_area_nm2(gx, gy, z)
            if n == 200: exact = area
            errors.append(area)
        self.assertLess(abs(errors[2] - exact), abs(errors[0] - exact))
        self.assertTrue(np.allclose(z[0], z[-1]))
        self.assertTrue(np.allclose(z[:, 0], z[:, -1]))


if __name__ == "__main__":
    unittest.main()
