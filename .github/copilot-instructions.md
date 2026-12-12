# BregmanClustering repository guidance

## Commands

- Install the Python package and its declared dependencies from the repository root:

  ```bash
  python -m pip install -e .
  ```

- Run the native-extension and spectral-metric tests with the standard library runner:

  ```bash
  python -m unittest tests.test_native tests.test_spectral_metrics
  ```

  Run one test with its fully qualified name:

  ```bash
  python -m unittest tests.test_native.EdgeStatisticsTests.test_mem_efficient_model_uses_native_statistics
  ```

- The repository has no linter configuration. The root `README.md` contains the maintained NumPy-model smoke example for broader clustering-path changes.
- `BregmanClustering._native` resolves to the compiled pybind11 extension after installation; its Python fallback keeps source-tree and notebook imports usable when the extension has not yet been built.
- The Julia ABCD graph-generator component has its own Docker workflow:

  ```bash
  cd ABCDGraphGenerator.jl
  make build
  make run
  ```

  From the resulting container, run the Julia utilities with `conf/config.toml`. Generated paths must remain under `ABCDGraphGenerator.jl/output/` so the compose volume preserves them.

## Architecture

- `BregmanClustering/` is the primary NumPy/scikit-learn implementation. `models.py` contains all estimators. The maintained graph-and-attribute models are `BregmanClusteringMemEfficient` (default for large, sparse graphs), `BregmanNodeEdgeAttributeGraphClusteringEfficient` (vectorized but more memory-intensive), and `BregmanNodeEdgeAttributeGraphClusteringSoft` (fuzzy memberships). Dense and legacy estimators in the same file are retained for compatibility rather than being the primary path.
- The maintained sparse models share `_AttributedClusteringMixin` and `_SparseGraphClusteringMixin`: initialization is delegated to `BregmanInitializer/init_cluster.py`, then an EM-like loop alternates membership assignment with attribute, edge-density, and edge-weight mean estimation. `BregmanClusteringMemEfficient` intentionally uses loop-based means and joblib/memmap assignment to avoid the `k x k x n x n` tensors used by the vectorized and soft variants.
- Divergence functions and exponential-family `phi`/`psi` lookup tables live in `BregmanClustering/divergences.py`. `BregmanClusteringTorch/` provides a PyTorch/PyG implementation and wrapper; `BregmanKernel/` is a separate spectral/kernel baseline.
- `BregmanTests/benchmark.py` generates weighted SBMs and drives comparisons among the NumPy, Torch, kernel, and external algorithms. Its optional baselines depend on the checked-out `CSBM`, `AttributedSBM`, `validation_indices`, and `ABCDGraphGenerator.jl` repositories. The root `validation_indices/` package independently exposes clustering-quality metrics through `Indices` and `NamedIndices`.
- `ABCDGraphGenerator.jl/` is a pinned nested Julia repository for generating power-law community graphs. The R `AttributedSBM/` and Python `CSBM/` directories are external comparison implementations; avoid changing them when modifying the primary Bregman models.

## Model and data conventions

- Preserve the sparse-model input contract: `fit(edge_index, X, Y, Z_init=None)`, where `edge_index` is `(source_indices, target_indices)`, `X` is an `|E| x d` edge-weight matrix in exactly that edge order, and `Y` is `n_nodes x n_features`. A dense `n x n x d` `X` is accepted and internally indexed by `edge_index`. `predict(...)` returns labels from the fitted memberships; it is not an out-of-sample graph prediction API.
- Keep estimator constructors scikit-learn compatible: parameters become instance attributes, `fit` returns `self`, and learned memberships are stored in `predicted_memberships` (`n_nodes x n_clusters`). Hard models use one-hot memberships; the soft model stores per-node probability vectors.
- Distribution names are lowercase lookup keys (`bernoulli`, `gaussian`, `multinomial`, `exponential`, `poisson`). When adding a supported distribution, update the matching divergence/`phi`/`psi` tables and initializer logic together; update the NumPy, Torch, or kernel copies for every implementation that should support it.
- The initializer compares graph- and attribute-derived memberships using `chernoff`, `AIC`, or `random`. Preserve both sources (`memberships_from_graph` and `memberships_from_attributes`) and `graph_init`, since benchmarks inspect them.
- Do not run `BregmanTests/install_algos.sh` as a routine setup step: it removes and reclones `AttributedSBM`, `CSBM`, and data directories before installing the Julia generator. The benchmark configuration in `BregmanTests/cfg.py` also assumes execution from the repository root through its relative paths.
