"""Fallback reductions used when the optional C++ extension is not built."""

import numpy as np


def edge_statistics(sources, targets, labels, edge_weights, n_clusters):
    """Accumulate directed edge counts and feature-wise edge-weight sums."""
    sources = np.asarray(sources, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    edge_weights = np.asarray(edge_weights, dtype=float)

    if n_clusters <= 0:
        raise ValueError("n_clusters must be positive")
    if sources.ndim != 1 or targets.ndim != 1 or labels.ndim != 1:
        raise ValueError("edge indices and labels must be one-dimensional")
    if edge_weights.ndim != 2:
        raise ValueError("edge_weights must be a two-dimensional array")
    if len(sources) != len(targets) or len(sources) != len(edge_weights):
        raise ValueError("edge indices and edge weights must have the same length")
    if ((sources < 0) | (sources >= len(labels))).any() or (
        (targets < 0) | (targets >= len(labels))
    ).any():
        raise ValueError("edge index is outside the label range")
    if ((labels < 0) | (labels >= n_clusters)).any():
        raise ValueError("labels must be in [0, n_clusters)")

    source_clusters = labels[sources]
    target_clusters = labels[targets]
    edge_counts = np.zeros((n_clusters, n_clusters))
    weight_sums = np.zeros((n_clusters, n_clusters, edge_weights.shape[1]))
    np.add.at(edge_counts, (source_clusters, target_clusters), 1)
    np.add.at(weight_sums, (source_clusters, target_clusters), edge_weights)
    return edge_counts, weight_sums
