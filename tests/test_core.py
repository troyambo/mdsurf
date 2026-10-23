import math
import csv
import gzip
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN

from mdsurf.analysis import (
    _average, _finite_mean, _residue_centers_nm, _smoothing_sigma,
    _validate_box, _window_complete, _window_index,
)
from mdsurf.clustering import classify_frame, cluster_aggregates
from mdsurf.diagnostics import smoothing_diagnostics, write_smoothing_diagnostics
from mdsurf.geometry import interpolate_surface, surface_area_nm2, surface_normals
from mdsurf.models import (
    AggregateRecord, AnalysisConfig, AnalysisResult, FrameMembership, FrameMetrics, WindowResult,
)
from mdsurf.report import _summary, write_report


class ConfigTests(unittest.TestCase):
    def test_defaults_and_invalid_values(self):
        self.assertEqual(AnalysisConfig().window_ns, 3.0)
        for kwargs in ({"window_ns": 0}, {"dbscan_eps_nm": -1},
                       {"grid_size": 1}, {"smoothing_sigma": -0.1},
                       {"smoothing_width_nm": -0.1},
                       {"smoothing_width_nm": math.nan},
                       {"aggregate_cutoff_nm": 0}, {"min_micelle_size": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AnalysisConfig(**kwargs)


class ClusterTests(unittest.TestCase):
    def test_sparse_dbscan_matches_dense_periodic_reference(self):
        rng = np.random.default_rng(41)
        xy = rng.uniform(0., 10., (80, 2))
        xy[:8, 0] = np.array([.1, 9.9, .2, 9.8, .15, 9.85, .3, 9.7])
        xy[:8, 1] = 1.
        points = np.column_stack((xy, np.r_[np.full(40, 2.), np.full(40, 8.)]))
        box = np.array([10., 10., 12.])
        side, labels, inlier = classify_frame(points, box, 1.2, 3)
        expected_inlier = np.zeros(len(points), dtype=bool)
        for value in (0, 1):
            ids = np.flatnonzero(side == value)
            delta = np.abs(points[ids, None, :] - points[None, ids, :])
            delta[:, :, :2] = np.minimum(delta[:, :, :2], box[:2] - delta[:, :, :2])
            distances = np.linalg.norm(delta, axis=-1)
            dense = DBSCAN(eps=1.2, min_samples=3, metric="precomputed").fit_predict(distances)
            np.testing.assert_array_equal(labels[ids], dense)
            valid, counts = np.unique(dense[dense >= 0], return_counts=True)
            if len(valid):
                expected_inlier[ids] = dense == valid[np.argmax(counts)]
        np.testing.assert_array_equal(inlier, expected_inlier)

    def test_periodic_aggregate_components_and_open_z(self):
        points = np.array([
            [9.8, 9.8, 5.], [.1, 9.9, 5.], [9.9, .1, 5.], [.1, .1, 5.], [.2, .2, 5.],
            [5., 5., 5.], [5.3, 5., 5.], [5.6, 5., 5.],
            [7., 7., 5.], [1., 1., .1], [1., 1., 9.9],
            [9.9, 9.9, 5.],  # layer molecule adjacent to the micelle; excluded.
        ])
        off_layer = np.array([True] * 11 + [False])
        ids, kind, components = cluster_aggregates(
            points, np.array([10., 10., 10.]), off_layer, .65, 5
        )
        self.assertEqual([len(group) for group in components], [5, 3, 1, 1, 1])
        np.testing.assert_array_equal(kind[:5], ["micelle"] * 5)
        np.testing.assert_array_equal(kind[5:8], ["subaggregate"] * 3)
        np.testing.assert_array_equal(kind[8:11], ["monomer"] * 3)
        self.assertEqual(ids[-1], -1)
        self.assertEqual(kind[-1], "")

    def test_middle_aggregate_is_not_split_at_layer_dividing_z(self):
        xy = np.array([
            [1.8, 2.], [2., 2.], [2.2, 2.],
            [1.8, 2.2], [2., 2.2], [2.2, 2.2],
        ])
        lower = np.column_stack((xy, np.full(len(xy), 2.)))
        upper = np.column_stack((xy, np.full(len(xy), 8.)))
        middle = np.column_stack((
            np.array([[7., 7.], [7.1, 7.], [7., 7.1], [7.1, 7.1], [7.2, 7.]]),
            np.array([4.8, 4.9, 5., 5.1, 5.2]),
        ))
        points = np.vstack((lower, upper, middle))
        box = np.array([10., 10., 12.])
        side, _, inlier = classify_frame(points, box, .6, 3)
        self.assertEqual(set(side[-5:]), {0, 1})
        self.assertTrue(inlier[:12].all())
        self.assertFalse(inlier[-5:].any())
        _, kind, components = cluster_aggregates(points, box, ~inlier, .6, 5)
        self.assertEqual([len(group) for group in components], [5])
        np.testing.assert_array_equal(kind[-5:], ["micelle"] * 5)

    def test_periodic_main_cluster_and_smaller_cluster_and_noise(self):
        # Main group straddles X=0/10. Without minimum-image distance it splits.
        group = np.array([[0.1, 1], [9.9, 1], [0.2, 1.1], [9.8, 1.1], [0.0, 0.9]])
        other = np.array([[5, 5], [5.1, 5]])
        noise = np.array([[7, 7]])
        xy = np.vstack([group, other, noise])
        positions = np.vstack([
            np.column_stack([xy, np.full(len(xy), 2.0)]),
            np.column_stack([xy, np.full(len(xy), 8.0)]),
        ])
        side, labels, inlier = classify_frame(positions, np.array([10, 10, 12]), 0.36, 2)
        np.testing.assert_array_equal(side, [0] * 8 + [1] * 8)
        for offset in (0, 8):
            self.assertTrue(np.all(inlier[offset:offset + 5]))
            self.assertFalse(np.any(inlier[offset + 5:offset + 8]))
            self.assertTrue(np.all(labels[offset + 5:offset + 7] >= 0))
            self.assertEqual(labels[offset + 7], -1)

    def test_too_few_points_are_noise(self):
        positions = np.array([[1., 1., 2.], [2., 2., 8.]])
        _, labels, inlier = classify_frame(positions, np.array([10., 10., 10.]), 1., 5)
        np.testing.assert_array_equal(labels, [-1, -1])
        self.assertFalse(inlier.any())


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = np.meshgrid(np.linspace(0, 10, 21), np.linspace(0, 10, 21))
        self.box = np.array([10., 10., 20.])

    def test_flat_area_and_periodic_coverage(self):
        # Points do not include any edge; periodic copies must cover the grid.
        xy = np.array([[1, 1], [9, 1], [1, 9], [9, 9], [5, 5]], dtype=float)
        points = np.column_stack([xy, np.full(len(xy), 4.)])
        z = interpolate_surface(points, self.box, self.x, self.y, 1.5)
        self.assertTrue(np.isfinite(z).all())
        self.assertAlmostEqual(surface_area_nm2(self.x, self.y, z), 100., places=8)

    def test_degenerate_or_incomplete_surface_has_no_area(self):
        for points in (np.empty((0, 3)), np.array([[1., 1., 2.], [2., 2., 2.]]),
                       np.array([[1., 1., 2.], [2., 2., 2.], [3., 3., 2.]])):
            z = interpolate_surface(points, self.box, self.x, self.y, 0)
            self.assertTrue(np.isnan(z).all())
            self.assertTrue(math.isnan(surface_area_nm2(self.x, self.y, z)))
        z = np.full_like(self.x, 4.)
        z[0, 0] = np.nan
        self.assertTrue(math.isnan(surface_area_nm2(self.x, self.y, z)))

    def test_smoothed_nonflat_surface_has_exact_periodic_seam(self):
        px, py = np.meshgrid(np.arange(0.5, 10, 1.), np.arange(0.5, 10, 1.))
        heights = 4. + 0.4 * np.sin(2 * np.pi * px / 10) + 0.3 * np.cos(2 * np.pi * py / 10)
        points = np.column_stack((px.ravel(), py.ravel(), heights.ravel()))
        for sigma in (0., 1.5, (1.5, 2.0)):
            surface = interpolate_surface(points, self.box, self.x, self.y, sigma)
            self.assertTrue(np.isfinite(surface).all())
            np.testing.assert_array_equal(surface[0, :], surface[-1, :])
            np.testing.assert_array_equal(surface[:, 0], surface[:, -1])

    def test_unsupported_box_geometry(self):
        reference = np.array([100., 100., 200., 90., 90., 90.])
        _validate_box(reference, None)
        with self.assertRaisesRegex(ValueError, "orthorhombic"):
            _validate_box(np.array([100., 100., 200., 90., 90., 80.]), None)
        with self.assertRaisesRegex(ValueError, "variable box"):
            _validate_box(np.array([101., 100., 200., 90., 90., 90.]), reference)

    def test_periodic_area_weighted_normals(self):
        flat = np.full_like(self.x, 4.)
        upper = surface_normals(self.x, self.y, flat, side="upper")
        lower = surface_normals(self.x, self.y, flat, side="lower")
        np.testing.assert_allclose(upper, np.broadcast_to([0., 0., 1.], upper.shape), atol=1e-12)
        np.testing.assert_allclose(lower, np.broadcast_to([0., 0., -1.], lower.shape), atol=1e-12)
        z = 4. + .4 * np.sin(2 * np.pi * self.x / 10) + .3 * np.cos(2 * np.pi * self.y / 10)
        normals = surface_normals(self.x, self.y, z)
        np.testing.assert_array_equal(normals[0], normals[-1])
        np.testing.assert_array_equal(normals[:, 0], normals[:, -1])
        np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1., atol=1e-12)
        expected = np.array([-.4 * 2 * np.pi / 10, .3 * 2 * np.pi / 10, 1.])
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(normals[5, 0], expected, atol=.02)

    def test_missing_normal_stencil_is_invalid(self):
        z = np.full_like(self.x, 4.)
        z[2, 2] = np.nan
        normals = surface_normals(self.x, self.y, z)
        self.assertTrue(np.isnan(normals[2, 2]).all())
        self.assertTrue(np.isfinite(normals[10, 10]).all())
        self.assertTrue(np.isnan(surface_normals(self.x, self.y, np.full_like(z, np.nan))).all())


class WindowTests(unittest.TestCase):
    def test_frame_mean_and_physical_smoothing_width(self):
        self.assertEqual(_finite_mean([10., math.nan, 20.]), 15.)
        self.assertTrue(math.isnan(_finite_mean([math.nan])))
        sigma = _smoothing_sigma(
            AnalysisConfig(grid_size=11, smoothing_width_nm=0.2),
            np.array([10., 20., 30.]),
        )
        self.assertEqual(sigma, (0.1, 0.2))

    def test_time_boundary_and_partial_last_window(self):
        self.assertEqual(_window_index(2.8, 3.), 0)
        self.assertEqual(_window_index(2.9999999999, 3.), 1)
        self.assertEqual(_window_index(3., 3.), 1)
        self.assertTrue(_window_complete(0, 3., 10.2))
        self.assertFalse(_window_complete(3, 3., 10.2))
        self.assertTrue(_window_complete(3, 3., 12.))

    def test_average_excludes_missing_cells(self):
        actual = _average(np.array([[4., 0.]]), np.array([[2, 0]]))
        self.assertEqual(actual[0, 0], 2.)
        self.assertTrue(np.isnan(actual[0, 1]))

    def test_statistics_include_full_last_window_only(self):
        def window(index, complete, area):
            z = np.ones((2, 2))
            return WindowResult(index, index * 3., (index + 1) * 3., complete,
                                15, z, z, area, area, 5., 5., 5. / area, 5. / area)
        partial = _summary([window(0, True, 10.), window(1, False, 100.)])
        self.assertEqual(partial["area_upper_nm2_mean"], 10.)
        self.assertIsNone(partial["area_upper_nm2_sem"])
        full = _summary([window(0, True, 10.), window(1, True, 20.)])
        self.assertEqual(full["n_windows_for_stats"], 2)
        self.assertEqual(full["area_upper_nm2_mean"], 15.)


class CenterOfMassTests(unittest.TestCase):
    def test_whole_and_split_molecules_have_same_periodic_center(self):
        positions = np.array([
            [9.8, 9.8, 2.], [0.2, 0.2, 2.],
            [5., 5., 7.], [5.2, 5., 7.],
        ])
        masses = np.array([1., 3., 1., 1.])
        indices = np.array([0, 0, 1, 1])
        anchors = np.array([0, 2])
        box = np.array([10., 10., 10.])
        actual = _residue_centers_nm(positions, masses, indices, anchors, box)
        np.testing.assert_allclose(actual, [[.01, .01, .2], [.51, .5, .7]], atol=1e-12)
        shifted = positions.copy()
        shifted[:2, 0] += 10.
        shifted[:2, 1] -= 10.
        np.testing.assert_allclose(
            _residue_centers_nm(shifted, masses, indices, anchors, box), actual, atol=1e-12
        )

    def test_ambiguous_xy_or_periodic_z_is_rejected(self):
        box = np.array([10., 10., 10.])
        masses = np.ones(3)
        indices = np.zeros(3, dtype=int)
        anchors = np.array([0])
        with self.assertRaisesRegex(ValueError, "half the XY box"):
            _residue_centers_nm(np.array([[0., 1., 2.], [4., 1., 2.], [6., 1., 2.]]),
                                masses, indices, anchors, box)
        with self.assertRaisesRegex(ValueError, "periodic Z boundary"):
            _residue_centers_nm(np.array([[1., 1., .2], [1., 1., 9.8], [1., 2., 9.8]]),
                                masses, indices, anchors, box)


class ReportTests(unittest.TestCase):
    def test_smoothing_diagnostics_flat_periodic_surface(self):
        gx, gy = np.meshgrid(np.linspace(0., 10., 21), np.linspace(0., 10., 21))
        px, py = np.meshgrid(np.arange(1., 10., 2.), np.arange(1., 10., 2.))
        points = np.column_stack((px.ravel(), py.ravel(), np.full(px.size, 4.)))
        frame = FrameMembership(
            0, 0., 0, np.arange(len(points)), np.arange(len(points)), points,
            np.ones(len(points), dtype=int), np.zeros(len(points), dtype=int),
            np.ones(len(points), dtype=bool),
        )
        result = AnalysisResult(
            AnalysisConfig(grid_size=21), Path("top.gro"), Path("traj.xtc"),
            np.array([10., 10., 20.]), gx, gy, 0., None, [], [frame],
        )
        rows = smoothing_diagnostics(result, (0., 0.2), sample_frames=1)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertAlmostEqual(row["upper_heldout_rmse_nm"], 0., places=10)
            self.assertAlmostEqual(row["upper_train_area_mean_nm2"], 100., places=8)
            self.assertEqual(row["upper_heldout_points"], 5)
            self.assertTrue(math.isnan(row["lower_heldout_rmse_nm"]))
        with tempfile.TemporaryDirectory() as folder:
            write_smoothing_diagnostics(result, folder, widths_nm=(0., 0.2), sample_frames=1)
            with (Path(folder) / "smoothing_by_frame.csv").open() as handle:
                details = list(csv.DictReader(handle))
            self.assertEqual(len(details), 2)
            self.assertEqual({item["side"] for item in details}, {"upper"})

    def test_files_and_missing_numbers_are_portable(self):
        gx, gy = np.meshgrid([0., 1.], [0., 1.])
        invalid = np.full((2, 2), np.nan)
        window = WindowResult(0, 0., 3., False, 1, invalid, invalid,
                              math.nan, math.nan, 0., 0., math.nan, math.nan)
        frame = FrameMembership(
            0, 0., 0, np.array([0, 1]), np.array([20, 21]),
            np.array([[0., 0., 1.], [1., 1., 2.]], dtype=np.float32),
            np.array([0, 1]), np.array([-1, 0]), np.array([False, True]),
            np.array([0, -1]), np.array(["monomer", ""]),
        )
        result = AnalysisResult(AnalysisConfig(), Path("top.gro"), Path("traj.xtc"),
                                np.array([1., 1., 3.]), gx, gy, 0., None, [window], [frame],
                                [FrameMetrics(0, 0., 0, 1, 0, math.nan, math.nan,
                                              math.nan, math.nan, monomer_count=1)],
                                [AggregateRecord(0, 0., 0, 0, "monomer", 1,
                                                 np.array([0]), np.array([20]))])
        with tempfile.TemporaryDirectory() as folder:
            progress_output = io.StringIO()
            with redirect_stderr(progress_output):
                write_report(result, folder, progress=True)
            self.assertIn("Writing membership", progress_output.getvalue())
            root = Path(folder)
            self.assertEqual(
                {p.name for p in root.iterdir()},
                {"windows.csv", "frames.csv", "aggregates.csv", "membership.csv.gz",
                 "surfaces.npz", "summary.json",
                 "areas.png", "adsorption.png"},
            )
            with (root / "summary.json").open() as handle:
                summary = json.load(handle)
            self.assertEqual(summary["n_windows_for_stats"], 0)
            self.assertIsNone(summary["area_upper_nm2_mean"])
            self.assertEqual(summary["periodic_z"], "unsupported")
            with gzip.open(root / "membership.csv.gz", "rt") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["status"] for r in rows], ["noise", "inlier"])
            self.assertEqual([r["aggregate_kind"] for r in rows], ["monomer", ""])
            with (root / "aggregates.csv").open() as handle:
                aggregates = list(csv.DictReader(handle))
            self.assertEqual(aggregates[0]["n_molecules"], "1")
            self.assertEqual(aggregates[0]["member_indices"], "0")
            with (root / "frames.csv").open() as handle:
                frame_rows = list(csv.DictReader(handle))
            self.assertEqual(len(frame_rows), 1)
            self.assertEqual(frame_rows[0]["area_upper_nm2"], "")
            with np.load(root / "surfaces.npz", allow_pickle=False) as data:
                self.assertEqual(data["upper_nm"].shape, (1, 2, 2))
                self.assertEqual(data["upper_normals"].shape, (1, 2, 2, 3))

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly is unavailable")
    def test_optional_surface_figure(self):
        from mdsurf.viz import make_surface_figure

        gx, gy = np.meshgrid([0., 1.], [0., 1.])
        z = np.ones((2, 2))
        window = WindowResult(0, 0., 3., True, 1, z, z, 1., 1., 1., 1., 1., 1.)
        frame = FrameMembership(0, 0., 0, np.array([0]), np.array([1]),
                                np.array([[0., 0., 2.]]), np.array([1]),
                                np.array([-1]), np.array([False]))
        result = AnalysisResult(AnalysisConfig(), Path("top.gro"), Path("traj.xtc"),
                                np.array([1., 1., 3.]), gx, gy, 0., None, [window], [frame])
        figure = make_surface_figure(result)
        self.assertEqual(len(figure.frames), 1)
        self.assertEqual(len(figure.data), 5)
        with_normals = make_surface_figure(result, show_normals=True)
        self.assertEqual(len(with_normals.data), 7)
        with tempfile.TemporaryDirectory() as folder:
            html = Path(folder) / "surface.html"
            with_normals.write_html(html, include_plotlyjs="cdn")
            self.assertGreater(html.stat().st_size, 1000)

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly is unavailable")
    def test_3d_uses_representative_frame_only(self):
        from mdsurf.viz import make_surface_figure

        gx, gy = np.meshgrid(np.linspace(0., 1., 4), np.linspace(0., 1., 4))
        z = np.ones_like(gx)
        window = WindowResult(0, 0., 3., True, 3, z, z, 1., 1., 1., 1., 1., 1.)
        frames = [FrameMembership(
            i, float(i), 0, np.array([0]), np.array([10]),
            np.array([[float(i + 1), .5, 2.]]), np.array([1]), np.array([-1]),
            np.array([False]), np.array([0]), np.array(["monomer"]),
        ) for i in range(3)]
        result = AnalysisResult(AnalysisConfig(), Path("top.gro"), Path("traj.xtc"),
                                np.array([4., 4., 5.]), gx, gy, 0., 1., [window], frames)
        figure = make_surface_figure(result)
        self.assertEqual(list(figure.data[2].x), [2.])
        self.assertIn("COM frame 1", figure.layout.title.text)

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly is unavailable")
    def test_3d_micelle_hover_shows_aggregation_number(self):
        from mdsurf.viz import make_surface_figure

        gx, gy = np.meshgrid(np.linspace(0., 1., 4), np.linspace(0., 1., 4))
        z = np.ones_like(gx)
        window = WindowResult(0, 0., 3., True, 1, z, z, 1., 1., 1., 1., 1., 1.)
        frame = FrameMembership(
            0, 0., 0, np.arange(5), np.arange(20, 25),
            np.column_stack((np.linspace(.1, .5, 5), np.full(5, .5), np.full(5, 2.))),
            np.ones(5, dtype=int), np.zeros(5, dtype=int), np.zeros(5, dtype=bool),
            np.zeros(5, dtype=int), np.array(["micelle"] * 5),
        )
        aggregate = AggregateRecord(0, 0., 0, 0, "micelle", 5,
                                    np.arange(5), np.arange(20, 25))
        result = AnalysisResult(AnalysisConfig(), Path("top.gro"), Path("traj.xtc"),
                                np.array([1., 1., 3.]), gx, gy, 0., None,
                                [window], [frame], aggregates=[aggregate])
        figure = make_surface_figure(result)
        self.assertEqual(len(figure.data[4].x), 5)
        self.assertEqual(set(figure.data[4].customdata[:, 2]), {5})


if __name__ == "__main__":
    unittest.main()
