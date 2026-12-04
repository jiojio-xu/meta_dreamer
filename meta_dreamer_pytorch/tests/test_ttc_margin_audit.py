"""Check vectorized margin TTC against the production scalar implementation."""
import unittest
import numpy as np
from meta_dreamer_pytorch.experiment_pipeline.live_ttc import nearest_conflicts
from meta_dreamer_pytorch.scripts.diagnostics.audit_ttc_margin import ttc_nearest


class MarginTTCAuditTest(unittest.TestCase):
    def test_random_scenes_match_scalar(self):
        rng = np.random.default_rng(43)
        n, k = 100, 12
        objects = np.zeros((n, k, 8))
        objects[:, :, 0] = np.arange(k)
        objects[:, :, 1:3] = rng.uniform(-50, 50, (n, k, 2))
        objects[:, :, 3:5] = rng.uniform(-30, 30, (n, k, 2))
        objects[:, :, 5] = rng.uniform(-np.pi, np.pi, (n, k))
        objects[:, :, 6] = rng.uniform(3, 8, (n, k))
        objects[:, :, 7] = rng.uniform(1.5, 2.5, (n, k))
        # Missing actors must stay excluded even after filling their NaNs.
        objects[::2, -1, :] = np.nan
        pos, vel = rng.uniform(-5, 5, (n, 2)), rng.uniform(-30, 30, (n, 2))
        heading = rng.uniform(-np.pi, np.pi, n)
        dims = np.tile([4.5, 1.8], (n, 1))
        data = {'safety_nearby': objects, 'position_m': pos, 'safety_ego_velocity': vel,
                'safety_ego_heading': heading, 'safety_ego_dimensions': dims}
        for margin in (0, .25, .5):
            result = ttc_nearest(data, margin)
            for i in range(n):
                ego = {'position': pos[i], 'velocity': vel[i], 'heading': heading[i],
                       'length': dims[i, 0] + 2*margin, 'width': dims[i, 1] + 2*margin}
                other = [{'id': int(x[0]), 'position': x[1:3], 'velocity': x[3:5],
                          'heading': x[5], 'length': x[6]+2*margin, 'width': x[7]+2*margin}
                         for x in objects[i] if np.isfinite(x[0])]
                expected = nearest_conflicts(ego, other)['swept_ttc']
                if np.isnan(expected):
                    self.assertTrue(np.isnan(result[i]))
                else:
                    self.assertAlmostEqual(expected, result[i], places=6)


if __name__ == '__main__':
    unittest.main()
