"""Lightweight k-means used to seed the genetic algorithm.

The original project seeded its population from external clustering tools
(k-means, WGCNA, Clust) via the ``InpPartition`` class.  This module provides a
dependency-free (numpy-only) k-means so the GA can bootstrap itself with strong
candidate partitions without requiring scikit-learn.

For row-standardized data, Euclidean k-means is monotonically related to the
correlation structure, so these seeds help the correlation-based objective just
as much as the geometric ones.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

__all__ = ["kmeans", "kmeans_seeds", "compute_tom", "correlation_seeds", "coverage_pruned_seeds"]


def kmeans(X: np.ndarray, k: int, rng: np.random.Generator,
           n_init: int = 3, max_iter: int = 50) -> np.ndarray:
    """k-means clustering returning 1-based labels.

    Uses k-means++ initialization and keeps the best of ``n_init`` restarts by
    within-cluster sum of squares.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    k = min(k, n)
    if k <= 1:
        return np.ones(n, dtype=int)

    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        centroids = _kpp_init(X, k, rng)
        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dists = _sqdist(X, centroids)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
            for c in range(k):
                members = X[labels == c]
                if members.size:
                    centroids[c] = members.mean(axis=0)
                else:
                    centroids[c] = X[rng.integers(0, n)]
        inertia = float(np.sum(np.min(_sqdist(X, centroids), axis=1)))
        if inertia < best_inertia:
            best_inertia, best_labels = inertia, labels

    return best_labels + 1  # 1-based labels


def _sqdist(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between rows of X and each centroid.

    Uses the BLAS identity ``||x||^2 + ||c||^2 - 2 x.c`` instead of allocating
    an ``(n, k, d)`` intermediate tensor, avoiding gigabyte allocations when
    ``d`` contains thousands of expression samples.
    """
    x2 = np.einsum("ij,ij->i", X, X)
    c2 = np.einsum("ij,ij->i", centroids, centroids)
    d2 = x2[:, None] + c2[None, :] - 2.0 * (X @ centroids.T)
    return np.maximum(d2, 0.0)


def _kpp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ centroid initialization."""
    n = X.shape[0]
    centroids = np.empty((k, X.shape[1]))
    centroids[0] = X[rng.integers(0, n)]
    closest = np.sum((X - centroids[0]) ** 2, axis=1)
    for i in range(1, k):
        total = closest.sum()
        if total == 0:
            centroids[i] = X[rng.integers(0, n)]
        else:
            probs = closest / total
            centroids[i] = X[rng.choice(n, p=probs)]
        closest = np.minimum(closest, np.sum((X - centroids[i]) ** 2, axis=1))
    return centroids


def kmeans_seeds(X: np.ndarray, g_max: int, rng: np.random.Generator,
                 restarts: int = 2) -> list:
    """Generate k-means seed partitions for every k in ``2..g_max``.

    Returns a list of 1-based label vectors (with ``restarts`` partitions per k)
    to inject into the GA's initial population.
    """
    seeds = []
    for k in range(2, max(2, g_max) + 1):
        for _ in range(restarts):
            seeds.append(kmeans(X, k, rng))
    return seeds


def compute_tom(abscor: np.ndarray, power: int = 6) -> np.ndarray:
    """Unsigned Zhang-Horvath Topological Overlap Matrix (zero diagonal).

    Computes ``W = |R|^power`` with zero diagonal and returns the shared-neighbor
    topological overlap matrix ``TOM in [0, 1]`` via a single BLAS matrix
    multiply ``W @ W``.
    """
    A = np.asarray(abscor, dtype=float)
    W = np.power(np.clip(A, 0.0, 1.0), power)
    np.fill_diagonal(W, 0.0)
    k = W.sum(axis=1)
    L = W @ W
    denom = np.minimum(k[:, None], k[None, :]) + 1.0 - W
    with np.errstate(divide="ignore", invalid="ignore"):
        tom = np.where(denom > 0.0, (L + W) / denom, 0.0)
    tom = 0.5 * (tom + tom.T)
    np.fill_diagonal(tom, 0.0)
    return np.clip(tom, 0.0, 1.0)


def correlation_seeds(cor: np.ndarray, g_max: int,
                      include_tom: bool = False,
                      include_weighted: bool = False) -> list:
    """Seed partitions from hierarchical clustering of the correlation matrix.

    For a correlation-based objective, Euclidean k-means is a poor seeder:
    elements that are strongly *anti*-correlated (and so coherent under the
    absolute-correlation log-likelihood) are far apart in Euclidean space and
    get split.  This routine instead clusters on the correlation distance
    ``d = 1 - |R|`` with agglomerative linkage -- the classical co-expression
    clustering strategy -- which produces seeds that already respect the
    correlation structure the GA is asked to optimize.

    By default two linkage methods (average and complete) are used for
    diversity across ``k`` in ``2..g_max``.  When ``include_tom`` is true,
    agglomerative cuts of the topological overlap dissimilarity ``1 - TOM`` are
    also appended.
    """
    cor = np.asarray(cor, dtype=float)
    n = cor.shape[0]
    if n < 2:
        return [np.ones(n, dtype=int)]
    abscor = np.abs(cor)
    matrices = [abscor]
    if include_tom and n >= 4:
        matrices.append(compute_tom(abscor, power=6))

    methods = ("average", "complete", "weighted") if include_weighted else ("average", "complete")
    max_k = min(max(2, g_max), n)
    seeds = []
    for sim in matrices:
        dist = 1.0 - np.clip(sim, 0.0, 1.0)
        np.fill_diagonal(dist, 0.0)
        dist = np.clip((dist + dist.T) / 2.0, 0.0, None)
        condensed = squareform(dist, checks=False)
        for method in methods:
            Z = linkage(condensed, method=method)
            for k in range(2, max_k + 1):
                seeds.append(fcluster(Z, t=k, criterion="maxclust").astype(int))
    return seeds


def coverage_pruned_seeds(abscor: np.ndarray, base_seeds: list,
                          keep_fractions=(0.2, 0.4, 0.6, 0.8)) -> list:
    """Create partial-coverage seed partitions by pruning low-affinity members.

    Used when ``all_in_clusters=False`` so multi-objective and background-aware
    searches start with candidates spanning the full coverage spectrum.
    """
    if not base_seeds:
        return []
    A = np.asarray(abscor, dtype=float).copy()
    np.fill_diagonal(A, 1.0)
    n = A.shape[0]
    picks = sorted(set([
        len(base_seeds) // 4,
        len(base_seeds) // 2,
        (3 * len(base_seeds)) // 4,
        len(base_seeds) - 1,
    ]))
    out = []
    for bi in picks:
        if 0 <= bi < len(base_seeds):
            base = np.asarray(base_seeds[bi], dtype=int)
            aff = np.zeros(n, dtype=float)
            for c in np.unique(base):
                if c <= 0:
                    continue
                idx = np.where(base == c)[0]
                if idx.size > 1:
                    aff[idx] = (A[np.ix_(idx, idx)].sum(axis=1) - 1.0) / float(idx.size - 1)
            for frac in keep_fractions:
                thr = float(np.quantile(aff, 1.0 - frac))
                pruned = np.where(aff >= thr, base, 0).astype(int)
                out.append(pruned)
    return out
