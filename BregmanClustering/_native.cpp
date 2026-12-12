#include <cstdint>
#include <algorithm>
#include <stdexcept>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {

py::tuple edge_statistics(
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> sources,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> targets,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> labels,
    py::array_t<double, py::array::c_style | py::array::forcecast> edge_weights,
    std::int64_t n_clusters) {
    const auto source = sources.unchecked<1>();
    const auto target = targets.unchecked<1>();
    const auto cluster_labels = labels.unchecked<1>();
    const auto weights = edge_weights.unchecked<2>();

    if (n_clusters <= 0) {
        throw std::invalid_argument("n_clusters must be positive");
    }
    if (source.shape(0) != target.shape(0) || source.shape(0) != weights.shape(0)) {
        throw std::invalid_argument("edge indices and edge weights must have the same length");
    }

    const auto n_nodes = cluster_labels.shape(0);
    const auto n_features = weights.shape(1);
    py::array_t<double> edge_counts({n_clusters, n_clusters});
    py::array_t<double> weight_sums({n_clusters, n_clusters, n_features});
    std::fill_n(edge_counts.mutable_data(), n_clusters * n_clusters, 0.0);
    std::fill_n(
        weight_sums.mutable_data(),
        n_clusters * n_clusters * n_features,
        0.0);
    auto counts = edge_counts.mutable_unchecked<2>();
    auto sums = weight_sums.mutable_unchecked<3>();

    for (std::int64_t edge = 0; edge < source.shape(0); ++edge) {
        const auto source_node = source(edge);
        const auto target_node = target(edge);
        if (source_node < 0 || source_node >= n_nodes || target_node < 0 || target_node >= n_nodes) {
            throw std::invalid_argument("edge index is outside the label range");
        }

        const auto source_cluster = cluster_labels(source_node);
        const auto target_cluster = cluster_labels(target_node);
        if (source_cluster < 0 || source_cluster >= n_clusters ||
            target_cluster < 0 || target_cluster >= n_clusters) {
            throw std::invalid_argument("labels must be in [0, n_clusters)");
        }

        counts(source_cluster, target_cluster) += 1.0;
        for (std::int64_t feature = 0; feature < n_features; ++feature) {
            sums(source_cluster, target_cluster, feature) += weights(edge, feature);
        }
    }

    return py::make_tuple(edge_counts, weight_sums);
}

}  // namespace

PYBIND11_MODULE(_native, module) {
    module.doc() = "Native reductions for sparse Bregman graph clustering.";
    module.def(
        "edge_statistics",
        &edge_statistics,
        py::arg("sources"),
        py::arg("targets"),
        py::arg("labels"),
        py::arg("edge_weights"),
        py::arg("n_clusters"));
}
