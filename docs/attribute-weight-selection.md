# Eigenvalue-based estimation of `attribute_weight`

`combined_normalized_affinity(A, Y, attribute_weight=w)` blends a
degree-normalized graph affinity `S_g` with a normalized attribute affinity
`S_a`:

\[
S(w) = (1 - w) S_g + w S_a.
\]

The weight can be estimated once before clustering from the eigenvalues of
the graph-only and attribute-only affinities. It requires only the expected
number of communities `k`.

## Spectral separability

For a view `v`, order the eigenvalues of its normalized affinity as
\(\lambda_{v,1} \geq \ldots \geq \lambda_{v,n}\). Define its clustering
separability as:

\[
q_v =
\frac{\max(\lambda_{v,k} - \lambda_{v,k+1}, 0)}
     {\sqrt{\frac{1}{n-k}\sum_{i=k+1}^{n}\lambda_{v,i}^{2}}}.
\]

The numerator is the eigengap at the proposed number of communities. The
denominator is the RMS spectral tail, which estimates the noise floor.
Larger `q_v` means that view has a cleaner `k`-community signal and is easier
to cluster on its own.

## Closed-form weight

Weight each view in proportion to its separability:

\[
\boxed{
w_{\mathrm{attr}} =
\frac{q_a}{q_g + q_a}
}
\]

The graph coefficient remains `1 - w_attr`. If both separability scores are
zero, use `w_attr = 0.5`.

```python
from BregmanKernel.spectral_metrics import (
    estimate_attribute_weight,
    spectral_separability,
)

w_attr = estimate_attribute_weight(A, Y, n_clusters=k)
```

`spectral_separability` can also be called on the graph-only and
attribute-only affinities to report why the estimator favored one view. This
is a direct eigendecomposition-based estimate, not a grid search or any
resampling procedure.
