import unittest

import numpy as np

from mdsurf.convergence import ConvergenceConfig, _select_eps, select_even_frames


class ConvergenceTests(unittest.TestCase):
    def test_frames_are_spread_over_trajectory(self):
        np.testing.assert_array_equal(select_even_frames(5, 3), [0, 2, 4])

    def test_stable_eps_is_selected(self):
        settings = ConvergenceConfig(dbscan_eps=(.6, .8, 1., 1.2))
        rows = [{"eps": eps, "retention_min": .995 if eps >= .8 else .98,
                 "transition_p95_to_next": .001}
                for eps in settings.dbscan_eps]
        self.assertEqual(_select_eps(rows, settings), (.8, True))


if __name__ == "__main__":
    unittest.main()
