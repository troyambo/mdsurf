import unittest
import numpy as np

from mdsurf.analysis import _residue_centers
from mdsurf.clustering import cluster_aggregates
from mdsurf.geometry import surface_area, surface_normals


class SurfaceTests(unittest.TestCase):
    def test_molecule_crosses_periodic_edges(self):
        atoms = np.array([[98., 10., 98.], [2., 10., 2.]])
        center = _residue_centers(atoms, np.ones(2), np.zeros(2, dtype=int),
                                     np.array([0]), np.array([100., 100., 100.]))
        np.testing.assert_allclose(center, [[0., 1., 0.]], atol=1e-12)

    def test_micelle_can_cross_z_edge(self):
        points = np.array([[1., 1., .1], [1., 1., 9.9], [5., 5., 5.]])
        ids, kinds, groups = cluster_aggregates(points, np.array([10., 10., 10.]),
                                                 np.ones(3, dtype=bool), .4, 2)
        self.assertEqual(sorted(map(len, groups)), [1, 2])
        self.assertEqual(kinds[0], "micelle")
        self.assertEqual(ids[0], ids[1])

    def test_flat_surfaces_have_outward_normals_and_box_area(self):
        x, y = np.meshgrid(np.linspace(0, 10, 6), np.linspace(0, 10, 6))
        upper, lower = np.full(x.shape, 7.), np.full(x.shape, 3.)
        self.assertAlmostEqual(surface_area(x, y, upper), 100.)
        np.testing.assert_allclose(surface_normals(x, y, upper, side="upper")[..., 2], 1.)
        np.testing.assert_allclose(surface_normals(x, y, lower, side="lower")[..., 2], -1.)

if __name__ == "__main__":
    unittest.main()
