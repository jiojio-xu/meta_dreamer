import math
import unittest
import numpy as np
from experiment_pipeline.live_ttc import nearest_conflicts, swept_ttc


class LiveTTCTest(unittest.TestCase):
    def setUp(self):
        self.ego = dict(position=[0., 0.], velocity=[20., 0.], heading=0., length=4., width=2.)

    def vehicle(self, pos, velocity, heading=0.):
        return dict(id=7, position=pos, velocity=velocity, heading=heading, length=4., width=2.)

    def test_front_and_rear_closing(self):
        front = nearest_conflicts(self.ego, [self.vehicle([14., 0.], [15., 0.])])['front']
        self.assertAlmostEqual(front['gap'], 10.)
        self.assertAlmostEqual(front['ttc'], 2.)
        rear = nearest_conflicts(self.ego, [self.vehicle([-14., 0.], [25., 0.])])['rear']
        self.assertAlmostEqual(rear['ttc'], 2.)

    def test_receding_adjacent_and_overlap(self):
        safe = nearest_conflicts(self.ego, [self.vehicle([14., 0.], [25., 0.])])['front']
        self.assertTrue(math.isnan(safe['ttc']))
        self.assertIsNone(nearest_conflicts(self.ego, [self.vehicle([14., 4.], [15., 0.])])['front'])
        self.assertEqual(nearest_conflicts(self.ego, [self.vehicle([3., 0.], [20., 0.])])['front']['ttc'], 0.)
        self.assertIsNone(nearest_conflicts(self.ego, [self.vehicle([14., 0.], [-15., 0.], math.pi)])['front'])

    def test_swept_rectangle_lateral_approach_and_near_miss(self):
        crossing = self.vehicle([14., 4.], [15., -1.])
        self.assertAlmostEqual(swept_ttc(self.ego, crossing), 2.)
        near_miss = self.vehicle([14., 4.], [15., 0.])
        self.assertTrue(math.isnan(swept_ttc(self.ego, near_miss)))
        self.assertEqual(swept_ttc(self.ego, self.vehicle([3., 0.], [20., 0.])), 0.)
        wrong_way = self.vehicle([14., 0.], [-10., 0.], math.pi)
        outcome = nearest_conflicts(self.ego, [wrong_way])
        self.assertAlmostEqual(outcome['swept_ttc'], 1. / 3.)
        self.assertIsNone(outcome['front'])


if __name__ == '__main__':
    unittest.main()
