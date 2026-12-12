import unittest

import numpy as np

from BregmanKernel.spectral_metrics import (
    combined_normalized_affinity,
    estimate_attribute_weight,
    joint_spectral_gap,
    spectral_separability,
    spectral_view_agreement,
)


class SpectralMetricTests(unittest.TestCase):
    def setUp(self):
        self.adjacency = np.array(
            [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=float,
        )
        self.attributes = np.array([[0], [0.1], [5], [5.1]], dtype=float)

    def test_combined_affinity_is_symmetric(self):
        affinity = combined_normalized_affinity(self.adjacency, self.attributes)
        np.testing.assert_allclose(affinity, affinity.T)

    def test_joint_spectral_gap_is_positive_for_separated_views(self):
        self.assertGreater(joint_spectral_gap(self.adjacency, self.attributes, 2), 0)

    def test_spectral_view_agreement_is_bounded(self):
        agreement = spectral_view_agreement(self.adjacency, self.attributes, 2)
        self.assertGreaterEqual(agreement, 0)
        self.assertLessEqual(agreement, 1)

    def test_separability_and_estimated_weight_are_bounded(self):
        graph_affinity = combined_normalized_affinity(
            self.adjacency, self.attributes, attribute_weight=0.0
        )
        self.assertGreater(spectral_separability(graph_affinity, 2), 0)

        attribute_weight = estimate_attribute_weight(
            self.adjacency, self.attributes, 2
        )
        self.assertGreaterEqual(attribute_weight, 0)
        self.assertLessEqual(attribute_weight, 1)
