"""Partition representation and repair operators.

A *partition* is a 1-D integer vector assigning each of ``n`` elements to a
cluster.  Two initialization strategies are provided:

* random partitions (:func:`random_partition`), and
* partitions seeded from an external clustering file (:func:`read_partitions`),
  e.g. the output of k-means, WGCNA or Clust.

When ``all_in_clusters`` is true every element must belong to a cluster
(labels are ``1..k``).  Otherwise label ``0`` marks an unassigned element.

The repair helpers keep partitions valid during evolution: they relabel to
consecutive integers and guarantee at least two clusters so that the validity
metrics remain defined.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "random_partition",
    "read_partitions",
    "consolidate_labels",
    "canonical_labels",
    "repair",
]


def canonical_labels(labels, drop_singletons: bool = False) -> np.ndarray:
    """Relabel non-zero clusters to ``1..K`` in order of first appearance.

    Unassigned elements (label ``0``) remain ``0``.  Unlike
    :func:`consolidate_labels`, which orders cluster IDs by their old numeric
    values, this produces a permutation-invariant canonical representation so
    identical partitions with different cluster numbering share the same byte
    key for caching and deduplication.
    """
    arr = np.asarray(labels, dtype=int).copy()
    if arr.ndim != 1:
        raise ValueError("labels must be a 1-D array or sequence")
    if drop_singletons and arr.size:
        uniq, cnts = np.unique(arr, return_counts=True)
        for u, c in zip(uniq, cnts):
            if u > 0 and c < 2:
                arr[arr == u] = 0
    if arr.size == 0:
        return arr
    out = np.zeros(arr.size, dtype=int)
    nz = np.where(arr > 0)[0]
    if nz.size == 0:
        return out
    vals = arr[nz]
    _, first_idx = np.unique(vals, return_index=True)
    ordered_ids = vals[np.sort(first_idx)]
    max_id = int(ordered_ids.max())
    if max_id <= 4 * arr.size + 64:
        lut = np.zeros(max_id + 1, dtype=int)
        lut[ordered_ids] = np.arange(1, ordered_ids.size + 1, dtype=int)
        out[nz] = lut[vals]
    else:
        mapping = {int(old): new for new, old in enumerate(ordered_ids, start=1)}
        out[nz] = [mapping[int(v)] for v in vals]
    return out


def consolidate_labels(labels):
    """Relabel to consecutive integers, preserving the unassigned marker.

    If ``0`` (unassigned) is present, output labels start at ``0``; otherwise
    they start at ``1``.  Cluster identity is preserved, only the numbering is
    compacted.

    >>> consolidate_labels([6, 2, 0, 2, 1])
    [3, 2, 0, 2, 1]
    >>> consolidate_labels([9, 9, 2, 2, 4])
    [3, 3, 1, 1, 2]
    """
    # Fast path: an integer numpy array (what the GA and local search always
    # pass) needs no per-element type validation, and the relabelling vectorizes.
    # The elementwise check below is a Python loop over every label and was a
    # material share of total runtime when called once per individual.
    if (isinstance(labels, np.ndarray) and labels.ndim == 1
            and np.issubdtype(labels.dtype, np.integer) and labels.size
            and labels.min() >= 0):
        uniq, inv = np.unique(labels, return_inverse=True)
        if uniq[0] == 0:
            new = np.arange(uniq.size)           # 0 -> 0, rest 1, 2, ...
        else:
            new = np.arange(1, uniq.size + 1)
        return new[inv].tolist()

    labels = list(labels)
    if not all(isinstance(x, (int, np.integer)) or
               (isinstance(x, float) and float(x).is_integer())
               for x in labels):
        raise TypeError("Labels must be integers.")
    has_unassigned = 0 in labels

    if has_unassigned:
        # Map 0 -> 0, then the rest to 1, 2, ...
        others = sorted(set(labels) - {0})
        mapping = {0: 0}
        mapping.update({old: new for new, old in enumerate(others, start=1)})
    else:
        mapping = {old: new for new, old in enumerate(sorted(set(labels)), start=1)}

    try:
        return [mapping[label] for label in labels]
    except (KeyError, TypeError):
        raise TypeError("Labels must be integers.")


def random_partition(n_elements: int, g_max: int, all_in_clusters: bool,
                     rng: np.random.Generator) -> np.ndarray:
    """Generate a random partition of ``n_elements`` into up to ``g_max`` clusters.

    The realised number of clusters is itself random (between 2 and ``g_max``),
    which seeds the population with diverse cluster counts.
    """
    if not isinstance(n_elements, (int, np.integer)) or n_elements <= 0:
        raise ValueError("n_elements must be a positive integer")
    if not isinstance(g_max, (int, np.integer)) or g_max <= 0:
        raise ValueError("g_max must be a positive integer")

    low = 1 if all_in_clusters else 0
    # Ensure room for at least two distinct cluster ids.
    high = max(low + 1, int(rng.integers(low + 1, g_max + 1)) if g_max > low else low + 1)
    labels = rng.integers(low, high + 1, size=n_elements)
    return repair(labels, g_max, all_in_clusters, rng)


def read_partitions(path: str, sep: str = ",", expected_len: int | None = None):
    """Read seed partitions from a file: one partition per line.

    Returns a list of integer numpy arrays.  Non-integer tokens trigger a clear
    error.  Lines whose length does not match ``expected_len`` (when given) are
    skipped with no error so a partly-matching seed file is still usable.
    """
    partitions = []
    with open(path, "r") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            tokens = line.split(sep) if sep in line else line.split()
            try:
                vec = np.array([int(round(float(tok))) for tok in tokens], dtype=int)
            except ValueError:
                raise ValueError(
                    f"{path!r} line {lineno}: partition contains non-numeric values"
                )
            if expected_len is not None and vec.size != expected_len:
                continue
            partitions.append(vec)
    return partitions


def repair(labels, g_max: int, all_in_clusters: bool,
           rng: np.random.Generator, min_module_size: int = 1) -> np.ndarray:
    """Return a valid partition derived from ``labels``.

    Guarantees:

    * labels are consecutive integers (via :func:`consolidate_labels`);
    * the number of distinct clusters is between 2 and ``g_max``;
    * when ``all_in_clusters`` is true there are no ``0`` (unassigned) labels.

    Clusters are merged at random if there are more than ``g_max``; two
    non-empty clusters are created if a partition collapses below two clusters.
    """
    labels = np.asarray(labels, dtype=int).copy()
    n = labels.size

    if all_in_clusters:
        # Reassign any unassigned elements to a random existing/available cluster.
        zero_mask = labels == 0
        if zero_mask.any():
            labels[zero_mask] = rng.integers(1, max(2, g_max) + 1, size=int(zero_mask.sum()))
    elif min_module_size > 1 and n > 0:
        uniq, cnts = np.unique(labels, return_counts=True)
        for u, c in zip(uniq, cnts):
            if u > 0 and c < min_module_size:
                labels[labels == u] = 0

    labels = np.asarray(consolidate_labels(labels), dtype=int)

    # Cap the number of clusters at g_max by merging extras into existing ones.
    assigned = labels[labels != 0]
    uniques = np.unique(assigned)
    if uniques.size > g_max:
        counts = np.array([int(np.sum(labels == c)) for c in uniques])
        keep_idx = np.argsort(counts)[-g_max:]
        keep = set(uniques[keep_idx].tolist())
        keep_list = list(keep)
        for c in uniques:
            if c not in keep:
                if all_in_clusters:
                    labels[labels == c] = rng.choice(keep_list)
                else:
                    labels[labels == c] = 0
        labels = np.asarray(consolidate_labels(labels), dtype=int)

    # Guarantee at least two clusters so validity metrics stay defined.
    assigned = labels[labels != 0]
    n_assigned_clusters = np.unique(assigned).size
    if n_assigned_clusters < 2 and n >= 2:
        if n_assigned_clusters == 0:
            if all_in_clusters:
                labels[:] = 1
                idx = rng.choice(n, size=max(1, n // 2), replace=False)
                labels[idx] = 2
            else:
                k_pair = min(max(2, min_module_size), n // 2)
                idx = rng.choice(n, size=2 * k_pair, replace=False)
                labels[idx[:k_pair]] = 1
                labels[idx[k_pair:]] = 2
        else:
            # Exactly 1 assigned cluster exists.
            new_id = int(labels.max()) + 1
            if all_in_clusters:
                idx = rng.choice(n, size=max(1, n // 2), replace=False)
                labels[idx] = new_id
            else:
                zero_idx = np.where(labels == 0)[0]
                k_take = min(max(2, min_module_size), max(1, n // 2))
                if zero_idx.size >= k_take:
                    idx = rng.choice(zero_idx, size=k_take, replace=False)
                    labels[idx] = new_id
                else:
                    one_idx = np.where(labels > 0)[0]
                    if one_idx.size >= 2:
                        idx = rng.choice(one_idx, size=max(1, one_idx.size // 2), replace=False)
                        labels[idx] = new_id
                    else:
                        idx = rng.choice(n, size=max(1, n // 2), replace=False)
                        labels[idx] = new_id
        labels = np.asarray(consolidate_labels(labels), dtype=int)

    return labels
