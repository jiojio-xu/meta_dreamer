import unittest

import numpy as np

from experiment_pipeline.merge_semantics import MapSemanticResolver


class MergeSemanticResolverTest(unittest.TestCase):
    def setUp(self):
        self.resolver = MapSemanticResolver((
            ("ramp", np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)),
            ("mainline", np.asarray([[2, 0], [3, 0], [3, 1], [2, 1]], dtype=float)),
            ("corridor", np.asarray([[1, 0], [2, 0], [2, 1], [1, 1]], dtype=float)),
        ))

    def test_semantic_classes_and_unknown(self):
        self.assertEqual(self.resolver.classify(np.asarray([0.5, 0.5])), "ramp")
        self.assertEqual(self.resolver.classify(np.asarray([1.5, 0.5])), "corridor")
        self.assertEqual(self.resolver.classify(np.asarray([2.5, 0.5])), "mainline")
        self.assertEqual(self.resolver.classify(np.asarray([4.0, 0.5])), "unknown")

    def test_live_world_translation_is_undone(self):
        self.assertEqual(
            self.resolver.classify_world(np.asarray([12.5, -4.5]), np.asarray([10.0, -5.0])),
            "mainline",
        )


if __name__ == "__main__":
    unittest.main()
