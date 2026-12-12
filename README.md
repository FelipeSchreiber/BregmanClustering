# BregmanClustering

Bregman-divergence-based clustering for graphs with node attributes and
(optionally) edge weights. Each node is assigned to a cluster by minimizing a
combination of an attribute divergence and a graph/edge divergence, both
drawn from the exponential family (Gaussian, Bernoulli, Poisson, ...).

## Install

```
pip install --upgrade --force-reinstall git+https://github.com/FelipeSchreiber/BregmanClustering.git
```

## Which class should I use?

`BregmanClustering/models.py` exposes several estimators; the actively
maintained ones (used in the examples below and covered by the smoke tests)
are:

- `BregmanClusteringMemEfficient` — hard clustering, represents the graph as
  a sparse edge list. Good default choice for large/sparse graphs.
- `BregmanNodeEdgeAttributeGraphClusteringEfficient` — hard clustering,
  same sparse representation but with vectorized (tensordot-based) mean
  computations. Faster than `MemEfficient` for smaller/denser graphs at the
  cost of more memory.
- `BregmanNodeEdgeAttributeGraphClusteringSoft` — soft (fuzzy) clustering:
  every node gets a probability distribution over clusters instead of a
  hard label.

`BregmanNodeAttributeGraphClustering` and
`BregmanNodeEdgeAttributeGraphClustering` (dense adjacency-matrix variants)
and `BregmanHard`/`BregmanGraphPartitioning` (ported from the original
`bregclus` reference implementation) are kept for reference/backwards
compatibility but are not the primary, actively exercised code paths.

## Spectral diagnostics for attributed graphs

`BregmanKernel.spectral_metrics` provides complementary diagnostics for
spectral methods that use both views of an attributed graph:

- `joint_spectral_gap(A, Y, n_clusters)` measures separation after blending
  degree-normalized network and RBF attribute affinities.
- `spectral_view_agreement(A, Y, n_components)` measures overlap between the
  network and attribute eigenspaces, from 0 (unrelated) to 1 (identical).
- `combined_normalized_affinity(A, Y)` exposes the blended affinity used by
  the joint eigengap.
- `spectral_separability(affinity, n_clusters)` measures how clearly one
  affinity supports the requested communities from its eigengap and spectral
  tail noise.
- `estimate_attribute_weight(A, Y, n_clusters)` derives a one-shot blend
  coefficient by weighting the graph and attribute views by separability.

Use `attribute_weight` to tune the contribution of attributes (0 uses only
the graph; 1 uses only attributes), and `gamma` to explicitly set the RBF
attribute-affinity scale.

## Usage example
```python
##import model
from BregmanClustering.models import BregmanClusteringMemEfficient as hardBreg
from BregmanClustering.models import BregmanNodeEdgeAttributeGraphClusteringSoft as softBreg

""" Generate a benchmark with c=3 communities, each one with n=300 nodes, each one with attributes in R^d draw from specified distribution.
Edge weights can also be generate from a specified distribution, but only for 1-D. Requires a SBM probability matrix which describes the probability
connectivity between each community."""

from BregmanTests.benchmark import *
n_average = 5
n_clusters = 3
factor = 300
n = int(factor*n_clusters)
d = 1
sizes = [ n // n_clusters ]*np.ones( n_clusters, dtype = int )


attributes_distribution = "gaussian"
edge_distribution = "bernoulli"
weight_distribution = "exponential"
a_range = np.linspace(5,14,3)
r_range = np.linspace(0,0.7,3)*np.log(n)
P = np.array([[0.8, 0.2, 0.3],[0.2, 0.7, 0.4],[0.3, 0.4, 0.6]])
( X, Y, z_true, G) = BregmanBenchmark(P=P,communities_sizes=sizes,
                    att_variance=1,
                    attributes_distribution=attributes_distribution,
                    weight_variance=1,
                    weight_distribution=weight_distribution,
                    edge_distribution=edge_distribution,
                    run_torch=False,
                    initializer = 'chernoff',
                    hard_clustering=True, return_G=False).generate_benchmark_joint()

##X is the n x n weighted adjacency matrix. Converts to |E| x 1 matrix.
edge_index = X.nonzero()
E = X.reshape(n,n,-1)[edge_index[0],edge_index[1],:]

model = hardBreg(n_clusters=n_clusters,
                                        attributeDistribution=attributes_distribution,\
                                        edgeDistribution=edge_distribution,\
                                        weightDistribution=weight_distribution,\
                                        n_iters=25,
                                        initializer="chernoff")

preds = model.fit(edge_index,E,Y).predict( None, None)
```
