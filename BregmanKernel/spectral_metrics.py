"""Metrics for spectral clustering with graph and attribute views."""

import numpy as np
from sklearn.metrics.pairwise import pairwise_distances


def _validate_inputs(adjacency, attributes):
    adjacency = np.asarray(adjacency, dtype=float)
    attributes = np.asarray(attributes, dtype=float)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if attributes.ndim != 2 or attributes.shape[0] != adjacency.shape[0]:
        raise ValueError("attributes must have one row per graph node")
    if not np.isfinite(adjacency).all() or not np.isfinite(attributes).all():
        raise ValueError("adjacency and attributes must be finite")
    return adjacency, attributes


def _normalized_affinity(affinity):
    affinity = np.maximum((affinity + affinity.T) / 2, 0)
    np.fill_diagonal(affinity, 0)
    degree = affinity.sum(axis=1)
    inverse_sqrt_degree = np.zeros_like(degree)
    nonzero = degree > 0
    inverse_sqrt_degree[nonzero] = 1 / np.sqrt(degree[nonzero])
    return inverse_sqrt_degree[:, None] * affinity * inverse_sqrt_degree[None, :]


def attribute_affinity(attributes, gamma=None):
    """Return an RBF affinity with a scale inferred from nonzero distances."""
    squared_distances = pairwise_distances(attributes, metric="sqeuclidean")
    if gamma is None:
        nonzero_distances = squared_distances[squared_distances > 0]
        gamma = 1 / np.median(nonzero_distances) if nonzero_distances.size else 1.0
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    return np.exp(-gamma * squared_distances)


def combined_normalized_affinity(adjacency, attributes, attribute_weight=0.5, gamma=None):
    """Blend degree-normalized network and attribute affinities."""
    if not 0 <= attribute_weight <= 1:
        raise ValueError("attribute_weight must be between 0 and 1")
    adjacency, attributes = _validate_inputs(adjacency, attributes)
    network = _normalized_affinity(adjacency)
    attribute = _normalized_affinity(attribute_affinity(attributes, gamma=gamma))
    return (1 - attribute_weight) * network + attribute_weight * attribute


def joint_spectral_gap(adjacency, attributes, n_clusters, attribute_weight=0.5, gamma=None):
    """Return the relative eigengap after the requested cluster dimension."""
    affinity = combined_normalized_affinity(
        adjacency, attributes, attribute_weight=attribute_weight, gamma=gamma
    )
    n_nodes = affinity.shape[0]
    if not 1 <= n_clusters < n_nodes:
        raise ValueError("n_clusters must be between 1 and n_nodes - 1")
    eigenvalues = np.linalg.eigvalsh(affinity)[::-1]
    scale = max(abs(eigenvalues[0]), np.finfo(float).eps)
    return (eigenvalues[n_clusters - 1] - eigenvalues[n_clusters]) / scale


def spectral_separability(affinity, n_clusters):
    """Measure how clearly an affinity supports ``n_clusters`` communities.

    The score is the eigengap at the cluster dimension divided by the RMS
    magnitude of the remaining eigenvalues. Larger values indicate a clearer
    community signal relative to the spectral noise floor.
    """
    affinity = np.asarray(affinity, dtype=float)
    if affinity.ndim != 2 or affinity.shape[0] != affinity.shape[1]:
        raise ValueError("affinity must be a square matrix")
    if not np.isfinite(affinity).all():
        raise ValueError("affinity must be finite")
    n_nodes = affinity.shape[0]
    if not 1 <= n_clusters < n_nodes:
        raise ValueError("n_clusters must be between 1 and n_nodes - 1")

    eigenvalues = np.linalg.eigvalsh((affinity + affinity.T) / 2)[::-1]
    eigengap = max(eigenvalues[n_clusters - 1] - eigenvalues[n_clusters], 0)
    tail_noise = np.sqrt(np.mean(np.square(eigenvalues[n_clusters:])))
    return eigengap / max(tail_noise, np.finfo(float).eps)


def estimate_attribute_weight(adjacency, attributes, n_clusters, gamma=None):
    """Estimate the attribute coefficient from graph and attribute separability."""
    graph_affinity = combined_normalized_affinity(
        adjacency, attributes, attribute_weight=0.0, gamma=gamma
    )
    attribute_affinity = combined_normalized_affinity(
        adjacency, attributes, attribute_weight=1.0, gamma=gamma
    )
    graph_separability = spectral_separability(graph_affinity, n_clusters)
    attribute_separability = spectral_separability(attribute_affinity, n_clusters)
    total_separability = graph_separability + attribute_separability
    if total_separability <= np.finfo(float).eps:
        return 0.5
    return attribute_separability / total_separability


def spectral_view_agreement(adjacency, attributes, n_components, gamma=None):
    """Return projector overlap between the network and attribute eigenspaces."""
    adjacency, attributes = _validate_inputs(adjacency, attributes)
    n_nodes = adjacency.shape[0]
    if not 1 <= n_components <= n_nodes:
        raise ValueError("n_components must be between 1 and n_nodes")

    network_values, network_vectors = np.linalg.eigh(_normalized_affinity(adjacency))
    attribute_values, attribute_vectors = np.linalg.eigh(
        _normalized_affinity(attribute_affinity(attributes, gamma=gamma))
    )
    del network_values, attribute_values
    network_basis = network_vectors[:, -n_components:]
    attribute_basis = attribute_vectors[:, -n_components:]
    return np.linalg.norm(network_basis.T @ attribute_basis, ord="fro") ** 2 / n_components
