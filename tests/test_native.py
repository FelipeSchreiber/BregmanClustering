import unittest

import numpy as np

from BregmanClustering._native import edge_statistics
from BregmanClustering.models import BregmanClusteringMemEfficient


class EdgeStatisticsTests(unittest.TestCase):
    def test_accumulates_directed_counts_and_weights(self):
        counts, weight_sums = edge_statistics(
            np.array([0, 1, 2], dtype=np.int64),
            np.array([1, 2, 0], dtype=np.int64),
            np.array([0, 1, 0], dtype=np.int64),
            np.array([[2.0, 4.0], [3.0, 6.0], [5.0, 10.0]]),
            2,
        )

        np.testing.assert_array_equal(counts, [[1.0, 1.0], [1.0, 0.0]])
        np.testing.assert_array_equal(
            weight_sums,
            [[[5.0, 10.0], [2.0, 4.0]], [[3.0, 6.0], [0.0, 0.0]]],
        )

    def test_rejects_out_of_range_edge_index(self):
        with self.assertRaisesRegex(ValueError, "outside the label range"):
            edge_statistics(
                np.array([2], dtype=np.int64),
                np.array([0], dtype=np.int64),
                np.array([0, 1], dtype=np.int64),
                np.ones((1, 1)),
                2,
            )

    def test_mem_efficient_model_uses_native_statistics(self):
        model = BregmanClusteringMemEfficient(n_clusters=2)
        model.edge_index = (np.array([0, 1, 2]), np.array([1, 2, 0]))
        memberships = np.array([[1, 0], [0, 1], [1, 0]])

        model.edge_means = model.computeEdgeMeans(memberships)
        weight_means = model.computeWeightMeans(
            np.array([[2.0], [3.0], [5.0]]), memberships
        )

        np.testing.assert_allclose(model.edge_means, [[0.25, 0.5], [0.5, 0.0]])
        np.testing.assert_allclose(weight_means[:, :, 0], [[5.0, 2.0], [3.0, 10.0 / 3.0]])
