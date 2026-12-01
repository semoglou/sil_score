# sil-score

<p align="center">
  <a href="https://pypi.org/project/sil-score/"><img src="https://img.shields.io/pypi/v/sil-score.svg?color=blue" alt="PyPI version"></a>&nbsp;&nbsp;
  <a href="https://pypi.org/project/sil-score/"><img src="https://img.shields.io/pypi/pyversions/sil-score.svg" alt="Python versions"></a>&nbsp;&nbsp;
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>&nbsp;&nbsp;
  <a href="https://pepy.tech/project/sil-score"><img src="https://pepy.tech/badge/sil-score" alt="Downloads"></a>
</p>


`sil-score` is a small Python package for exact and fast approximate silhouette scoring, cluster-level analysis, and visualization.

It extends the usual silhouette workflow with:

- per-sample silhouette scores
- micro-averaged silhouette score
- macro-averaged silhouette score
- individual cluster silhouette scores
- exact vs approximate comparison report
- silhouette visualization with optional smoothing
- overall silhouette distribution with histogram and kernel density estimation

The exact mode uses scikit-learn's `silhouette_samples`.  
The approximate mode uses Euclidean distances to cluster centroids, making it faster but not identical to the classical silhouette definition.

## Related packages

This package is part of a small clustering-validation ecosystem:

| Package | Purpose |
|---|---|
| [`intclustval`](https://pypi.org/project/intclustval/) | Internal clustering validation metrics |
| [`extclustval`](https://pypi.org/project/extclustval/) | External clustering validation metrics using ground-truth labels |
| [`sil-score`](https://pypi.org/project/sil-score/) | Exact and approximate silhouette scoring |

---

## Installation

Install from [PyPI](https://pypi.org/project/sil-score/):

```bash
pip install sil-score
```

## Quick example

```python
import numpy as np
from sil_score import (
    sil_samples,
    sil_score,
    sil_cluster_scores,
    sil_approximation_report,
    sil_plot,
)

X = np.array([
    [0.0],
    [2.0],
    [10.0],
    [12.0],
])

labels = np.array([0, 0, 1, 1])

samples = sil_samples(X, labels)
micro, macro = sil_score(X, labels, agg="both")
clusters = sil_cluster_scores(samples, labels)

print(samples)
print(micro)
print(macro)
print(clusters)
```

Output:

    [0.81818182 0.77777778 0.77777778 0.81818182]
    0.797979797979798
    0.797979797979798
    {0: 0.797979797979798, 1: 0.797979797979798}

## Functions

| Function | Description |
|---|---|
| `sil_samples` | Computes exact or approximate silhouette scores for individual samples |
| `sil_score` | Computes micro, macro, or both aggregate silhouette scores |
| `sil_cluster_scores` | Computes the mean silhouette score of each cluster |
| `sil_approximation_report` | Evaluates the accuracy of the centroid-based approximation |
| `sil_plot` | Visualizes silhouette profiles and the overall score distribution |

---

### `sil_samples`

```python
sil_samples(X, labels, approximation=False, centers=None)
```

Computes the silhouette score for each sample.

By default, it computes the exact silhouette values using scikit-learn.

```python
scores = sil_samples(X, labels)
```

For a faster centroid-based approximation:

```python
scores = sil_samples(X, labels, approximation=True)
```

You can also pass precomputed cluster centers:

```python
scores = sil_samples(
    X,
    labels,
    approximation=True,
    centers=centers,
)
```

If `centers=None`, the cluster centroids are computed automatically.

When precomputed centers are provided, they must have shape `(n_clusters, n_features)`, and cluster labels must be consecutive integers starting from zero. The rows of `centers` must follow the corresponding cluster label order.

The function returns a one-dimensional NumPy array containing one silhouette score per sample, in the original sample order.

---

### `sil_score`

```python
sil_score(X, labels, approximation=False, centers=None, agg="micro")
```

Computes an aggregate silhouette score using exact or approximate sample-level silhouette scores.

Three aggregation options are available:

| Aggregation | Description | Return type |
|---|---|---|
| `"micro"` | Mean of all sample-level silhouette scores | `float` |
| `"macro"` | Mean of the individual cluster silhouette scores | `float` |
| `"both"` | Computes both micro and macro silhouette scores | `tuple` |

#### Micro aggregation

Computes the mean of all sample-level silhouette scores. This is the usual average silhouette score. Larger clusters naturally have more influence because they contain more samples.

```python
# Exact micro silhouette score
score = sil_score(X, labels, agg="micro")

# Approximate micro silhouette score
score = sil_score(X, labels, approximation=True, agg="micro")
```

Micro aggregation is the default behavior.

```python
score = sil_score(X, labels)
```

#### Macro aggregation

Computes the mean silhouette score inside each cluster, then averages the cluster means equally. This gives every cluster the same importance, regardless of its size.

Macro aggregation is particularly useful when cluster sizes are imbalanced.

```python
# Exact macro silhouette score
score = sil_score(X, labels, agg="macro")

# Approximate macro silhouette score
score = sil_score(X, labels, approximation=True, agg="macro")
```

#### Both aggregations

Micro and macro silhouette scores can be computed simultaneously.

```python
micro, macro = sil_score(X, labels, agg="both")
```

The same option is available in approximate mode:

```python
micro, macro = sil_score(
    X,
    labels,
    approximation=True,
    agg="both",
)
```

Using `agg="both"` avoids computing the sample-level silhouette scores twice.

---

### `sil_cluster_scores`

```python
sil_cluster_scores(silhouette_scores, labels)
```

Computes the mean silhouette score of each individual cluster from previously computed sample-level silhouette scores.

The function returns a dictionary mapping each original cluster label to its corresponding mean silhouette score.

```python
scores = sil_samples(X, labels)

cluster_scores = sil_cluster_scores(scores, labels)

print(cluster_scores)
```

Example output:

```python
{
    0: 0.797979797979798,
    1: 0.797979797979798,
}
```

The function can also be used with approximate silhouette scores:

```python
scores = sil_samples(X, labels, approximation=True)

cluster_scores = sil_cluster_scores(scores, labels)
```

Original cluster labels are preserved, including non-consecutive integers and string labels.

Since the function operates directly on previously computed silhouette scores, no additional distance computations are required.

---

### `sil_approximation_report`

```python
sil_approximation_report(X, labels, centers=None, return_samples=False)
```

Compares exact silhouette scores with centroid-based approximate scores.

It returns a dictionary containing Pearson correlation, approximation error metrics, and summary statistics.

```python
report = sil_approximation_report(X, labels)

print(report)
```

The following metrics are included:

| Metric | Description |
|---|---|
| `correlation` | Pearson correlation between exact and approximate scores |
| `mean_absolute_error` | Mean absolute approximation error (MAE) |
| `mean_squared_error` | Mean squared approximation error (MSE) |
| `root_mean_squared_error` | Root mean squared approximation error (RMSE) |
| `max_absolute_error` | Maximum absolute approximation error |
| `mean_error` | Mean signed error (approximate minus exact) |
| `mean_exact_score` | Mean exact silhouette score |
| `mean_approximate_score` | Mean approximate silhouette score |
| `n_samples` | Number of samples |

Positive values of `mean_error` indicate that the approximation overestimates the exact silhouette scores on average, while negative values indicate underestimation.

Pearson correlation may be undefined when either set of silhouette scores is constant.

Use `return_samples=True` to also include the individual silhouette scores and approximation errors.

```python
report = sil_approximation_report(
    X,
    labels,
    return_samples=True,
)

exact_scores = report["exact_scores"]
approximate_scores = report["approximate_scores"]
errors = report["errors"]
absolute_errors = report["absolute_errors"]
```

Precomputed cluster centers can also be provided:

```python
report = sil_approximation_report(
    X,
    labels,
    centers=centers,
    return_samples=True,
)
```

Note that this function computes both exact and approximate silhouette scores. It is intended for evaluating approximation quality rather than accelerating silhouette computation.

---

### `sil_plot`

```python
sil_plot(
    silhouette_scores,
    labels,
    ax=None,
    smooth=False,
    distribution=False,
)
```

Creates a silhouette visualization from previously computed sample-level silhouette scores.

The visualization includes:

- individual cluster silhouette profiles
- distinct colors for each cluster
- highlighted negative silhouette scores
- cluster sizes and mean silhouette scores
- percentages of negative silhouette scores
- micro and macro silhouette reference lines
- an overall summary of the clustering solution

The function returns the main Matplotlib `Axes` object.

#### Basic silhouette visualization

```python
import matplotlib.pyplot as plt

scores = sil_samples(X, labels)

ax = sil_plot(scores, labels)

plt.show()
```

#### Smoothed silhouette visualization

Optional smoothing produces smoother cluster profiles without changing the original silhouette scores or the reported statistics.

```python
ax = sil_plot(
    scores,
    labels,
    smooth=True,
)

plt.show()
```

#### Silhouette visualization with distribution

The overall silhouette distribution can be displayed below the cluster profiles.

The distribution includes a histogram and, when available, a kernel density estimate (KDE). Positive and negative regions are distinguished using different colors.

```python
ax = sil_plot(
    scores,
    labels,
    smooth=True,
    distribution=True,
)

plt.show()
```

#### Approximate silhouette visualization

The same visualization options are available for approximate silhouette scores.

```python
scores = sil_samples(
    X,
    labels,
    approximation=True,
)

ax = sil_plot(
    scores,
    labels,
    smooth=True,
    distribution=True,
)

plt.show()
```

#### Using an existing Matplotlib Axes

The silhouette plot can also be integrated into an existing Matplotlib figure.

```python
fig, ax = plt.subplots(figsize=(12, 8))

sil_plot(
    scores,
    labels,
    ax=ax,
    smooth=True,
)

plt.show()
```

When `distribution=True`, `ax` must be `None`, since the extended visualization creates its own figure with two axes.

---

## Visualization example

The following example generates a synthetic dataset with five clusters of different sizes and dispersion levels.

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sil_score import sil_samples, sil_plot

X, labels = make_blobs(
    n_samples=[400, 280, 180, 120, 80],
    centers=[
        [-7, -3],
        [0, 7],
        [7, 0],
        [0, -5],
        [7, 7],
    ],
    cluster_std=[0.6, 0.9, 1.3, 1.5, 1.8],
    random_state=42,
)

scores = sil_samples(X, labels)

sil_plot(
    scores,
    labels,
    smooth=True,
    distribution=True,
)

plt.show()
```

The visualization can be generated using either exact or approximate silhouette scores, without changing the plotting workflow.

---

## Exact vs Approximate mode

### Exact mode

```python
scores = sil_samples(X, labels, approximation=False)
```

Uses the classical silhouette definition based on distances between samples.

For each sample, the silhouette coefficient is defined as:

$$
s(i) = \frac{b(i)-a(i)}{\max\{a(i),b(i)\}}
$$

where:

- $a(i)$ is the mean distance from sample $i$ to all other samples in its own cluster.
- $b(i)$ is the minimum mean distance from sample $i$ to the samples of any other cluster.

Exact silhouette computation has quadratic computational complexity with respect to the number of samples.

### Approximate mode

```python
scores = sil_samples(X, labels, approximation=True)
```

Uses Euclidean distances from each sample to cluster centroids instead of pairwise distances between samples.

The approximate silhouette coefficient is defined as:

$$
\hat{s}(i) =
\frac{\hat{b}(i)-\hat{a}(i)}
{\max\{\hat{a}(i),\hat{b}(i)\}}
$$

where:

- $\hat{a}(i)$ is the distance from sample $i$ to the centroid of its own cluster.
- $\hat{b}(i)$ is the minimum distance from sample $i$ to the centroid of any other cluster.

A small numerical safeguard is applied to the denominator to avoid division by zero.

Singleton clusters receive a silhouette score of zero.

### Computational complexity

Let:

- $n$ be the number of samples.
- $d$ be the number of features.
- $k$ be the number of clusters.

| Method | Distance computation | Time complexity |
|---|---|---|
| Exact | Sample-to-sample distances | $O(n^2d)$ |
| Approximate | Sample-to-centroid distances | $O(nkd)$ |

The centroid-based approximation can be significantly faster when the number of clusters is much smaller than the number of samples.

Its accuracy depends on the geometry, separation, and dispersion of the clusters.

The approximation is particularly suitable for compact, well-separated clusters, but may be less accurate for overlapping, elongated, or non-convex clusters.

The approximate silhouette score should therefore be interpreted as a centroid-based approximation rather than an exact replacement for the classical silhouette coefficient.

Use `sil_approximation_report` to evaluate approximation quality for a particular dataset and clustering solution.

---

## Micro vs Macro aggregation

Let $s(i)$ denote the silhouette score of sample $i$, and let $C_j$ denote the set of samples belonging to cluster $j$.

The micro-averaged silhouette score is defined as:

$$
S_{\mathrm{micro}} =
\frac{1}{n}\sum_{i=1}^{n}s(i)
$$

The silhouette score of cluster $j$ is defined as:

$$
S_j =
\frac{1}{|C_j|}
\sum_{i \in C_j}s(i)
$$

The macro-averaged silhouette score is defined as:

$$
S_{\mathrm{macro}} =
\frac{1}{k}\sum_{j=1}^{k}S_j
$$

| Aggregation | Weighting | Interpretation |
|---|---|---|
| Micro | Equal weight per sample | Overall sample-level clustering quality |
| Macro | Equal weight per cluster | Overall cluster-level clustering quality |

When all clusters have the same size, micro and macro aggregation are mathematically equivalent.

When cluster sizes differ, micro aggregation gives greater influence to larger clusters, while macro aggregation gives equal importance to every cluster.

Both aggregation methods are available for exact and approximate silhouette scores.

---

## Migrating from v0.1.x to v0.2.0

Version 0.2.0 introduces a unified API for silhouette computation, aggregation, cluster-level analysis, and visualization.

The previous micro and macro functions have been replaced by the unified `sil_score` function.

| Previous API | New API |
|---|---|
| `micro_sil_score(X, labels)` | `sil_score(X, labels, agg="micro")` |
| `macro_sil_score(X, labels)` | `sil_score(X, labels, agg="macro")` |
| Separate micro and macro calls | `sil_score(X, labels, agg="both")` |

The `weighted_macro_sil_score` function has been removed from the public API.

The `sil_samples` and `sil_approximation_report` functions retain their existing interfaces.

Two new functions are introduced:

- `sil_cluster_scores` for individual cluster silhouette scores.
- `sil_plot` for silhouette visualization.

Version 0.2.0 preserves the numerical behavior of exact and approximate silhouette computation across the tested regression cases. Minor floating-point differences may occur in macro aggregation due to the updated aggregation implementation.

---

## Requirements

`sil-score` requires Python 3.8 or later and depends on:

- NumPy (>= 1.21)
- scikit-learn (>= 1.0)
- SciPy (>= 1.7)
- Matplotlib (>= 3.5)

All dependencies are installed automatically when installing the package from PyPI.

## License

This project is licensed under the MIT License.
