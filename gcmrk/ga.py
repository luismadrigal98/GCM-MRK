"""Self-contained memetic genetic algorithm for metric-guided clustering.

The algorithm evolves a population of partitions (label vectors).  Each
partition is scored by one or more validity metrics (the "performance
targets").  Two optimization modes are supported:

``weighted``
    Combine the chosen metrics into a single fitness via direction-aware
    weights and run deduplicated elitist tournament selection with
    module-preserving crossover and memetic local search.

``nsga2``
    Treat the metrics as competing objectives and run memetic NSGA-II (fast
    vectorized non-dominated sorting, crowding distance, deduplicated Pareto
    fronts, scalarized local search for correlation cohesion-vs-coverage, and
    label-free Utopia / Kneedle / Pareto-Consensus representative selection).

The implementation depends only on numpy + scipy so it runs anywhere those are
available -- no DEAP, no scikit-learn, no compiled C extensions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

from .local import CorrelationRefiner, FactorRefiner, MultiObjectiveCorrelationRefiner
from .metrics import MetricSpec, estimate_background_correlation
from .partition import canonical_labels, consolidate_labels, random_partition, repair
from .seeding import correlation_seeds, coverage_pruned_seeds, kmeans_seeds

__all__ = ["GAConfig", "GAResult", "evolve"]

_KNEE_METHODS = ("utopia", "utopia_bg", "kneedle", "consensus")


@dataclass
class GAConfig:
    """Genetic-algorithm hyper-parameters."""

    g_max: int = 10
    all_in_clusters: bool = True
    population_size: int = 200
    generations: int = 100
    tournament_size: int = 3
    crossover_prob: float = 0.8
    mutation_prob: float = 0.2
    mutation_intensity: float = 0.05  # per-gene flip probability when mutating
    elitism: int = 5
    mode: str = "weighted"  # "weighted" or "nsga2"
    kmeans_restarts: int = 2  # k-means seed partitions per k (0 disables seeding)
    local_search: bool = True  # memetic refinement for correlation objectives
    min_module_size: int = 1  # minimum cluster size when all_in_clusters=False
    knee: str = "utopia"  # nsga2 representative selector: utopia | utopia_bg | kneedle | consensus
    seed: Optional[int] = None
    verbose: bool = False


@dataclass
class GAResult:
    """Outcome of an evolutionary run."""

    labels: np.ndarray                       # best partition (consolidated)
    scores: dict                             # metric name -> value for `labels`
    fitness: float                           # combined fitness of `labels`
    history: List[dict] = field(default_factory=list)  # per-generation stats
    pareto_front: Optional[List[dict]] = None          # nsga2 only


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
class _Evaluator:
    """Scores partitions against the selected metrics, with a canonical cache."""

    def __init__(self, metrics: Sequence[MetricSpec], X, cor,
                 unassigned_penalty: float):
        self.metrics = list(metrics)
        self.X = X
        self.cor = cor
        self.penalty = unassigned_penalty
        self.n_samples = int(X.shape[1]) if X is not None else int(cor.shape[0])
        self._cache: Dict[bytes, np.ndarray] = {}

    def raw_scores(self, labels: np.ndarray) -> np.ndarray:
        canon = canonical_labels(labels)
        key = canon.tobytes()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        out = np.empty(len(self.metrics), dtype=float)
        for i, spec in enumerate(self.metrics):
            payload = self.cor if spec.needs == "cor" else self.X
            if spec.needs == "cor":
                if spec.wants_n:
                    out[i] = spec.func(payload, canon, self.n_samples)
                else:
                    out[i] = spec.func(payload, canon)
            else:
                out[i] = spec.func(payload, canon, unassigned_penalty=self.penalty)
        self._cache[key] = out
        return out

    def weighted_fitness(self, labels: np.ndarray) -> float:
        raw = self.raw_scores(labels)
        weights = np.array([m.weight for m in self.metrics])
        norm = _normalize_for_sum(raw, self.metrics)
        return float(np.dot(weights, norm))

    def named_scores(self, labels: np.ndarray) -> dict:
        return {m.name: float(v) for m, v in zip(self.metrics, self.raw_scores(labels))}


def _normalize_for_sum(raw: np.ndarray, metrics: Sequence[MetricSpec]) -> np.ndarray:
    """Map each metric to a value suitable for the direction-weighted sum."""
    out = np.empty_like(raw)
    single = len(metrics) == 1
    for i, (val, m) in enumerate(zip(raw, metrics)):
        if not np.isfinite(val):
            out[i] = -1e6 * m.weight
        elif single:
            out[i] = val
        elif m.name in ("silhouette", "cohesion", "coverage"):
            out[i] = val
        else:
            out[i] = np.tanh(val / (abs(val) + 1.0)) if val != 0 else 0.0
    return out


# --------------------------------------------------------------------------- #
# Partition-aware genetic operators
# --------------------------------------------------------------------------- #
def _hungarian_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    g_max: int,
    all_in_clusters: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Label-aligned uniform crossover via Hungarian overlap matching.

    Cluster IDs are permutation-invariant: cluster ``1`` in ``p1`` may represent
    the exact same module as cluster ``4`` in ``p2``.  Aligning ``p2``'s IDs to
    ``p1`` before uniform crossover preserves consensus modules instead of
    shattering them.
    """
    n = p1.size
    if n < 2:
        return p1.copy(), p2.copy()
    u1 = [int(c) for c in np.unique(p1) if c > 0]
    u2 = [int(c) for c in np.unique(p2) if c > 0]
    if u1 and u2:
        M = np.zeros((len(u1), len(u2)), dtype=int)
        for i, c1 in enumerate(u1):
            m1 = (p1 == c1)
            for j, c2 in enumerate(u2):
                M[i, j] = int(np.sum(m1 & (p2 == c2)))
        row_ind, col_ind = linear_sum_assignment(-M)
        mapping = {}
        used = set()
        for r, c in zip(row_ind, col_ind):
            mapping[u2[c]] = u1[r]
            used.add(u1[r])
        nxt = max(u1, default=0) + 1
        for c2 in u2:
            if c2 not in mapping:
                while nxt in used:
                    nxt += 1
                mapping[c2] = nxt
                used.add(nxt)
                nxt += 1
        p2_al = np.zeros_like(p2)
        for c2, target in mapping.items():
            p2_al[p2 == c2] = target
    else:
        p2_al = p2.copy()

    mask = rng.random(n) < 0.5
    c1 = np.where(mask, p1, p2_al)
    c2 = np.where(mask, p2_al, p1)
    if all_in_clusters:
        z1 = c1 == 0
        if np.any(z1):
            c1[z1] = p1[z1]
        z2 = c2 == 0
        if np.any(z2):
            c2[z2] = p2[z2]
    return c1, c2


def _gpx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    abscor: np.ndarray,
    g_max: int,
    all_in_clusters: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Greedy Partition Crossover (Galinier & Hao, 1999) for module recombination.

    Alternately inherits intact modules from ``p1`` and ``p2`` and assigns any
    remaining elements by highest mean ``|R|`` affinity (when
    ``all_in_clusters=True``) or leaves them in ``0`` (when ``False``).
    """
    n = p1.size
    c1 = {int(c): set(np.where(p1 == c)[0].tolist()) for c in np.unique(p1) if c > 0}
    c2 = {int(c): set(np.where(p2 == c)[0].tolist()) for c in np.unique(p2) if c > 0}
    parents = [c1, c2]
    start = int(rng.integers(0, 2))

    child = np.zeros(n, dtype=int)
    next_id = 1
    for step in range(g_max):
        cur = parents[(start + step) % 2]
        oth = parents[(start + step + 1) % 2]
        best_cid, best_sz = None, 0
        for cid, members in cur.items():
            sz = len(members)
            if sz > best_sz or (sz == best_sz and sz > 0 and rng.random() < 0.5):
                best_cid, best_sz = cid, sz
        if best_cid is None or best_sz < 2:
            for cid, members in oth.items():
                sz = len(members)
                if sz > best_sz:
                    best_cid, best_sz = cid, sz
            if best_cid is None or best_sz < 2:
                break
            chosen = oth.pop(best_cid)
        else:
            chosen = cur.pop(best_cid)

        idx = np.fromiter(chosen, dtype=int)
        child[idx] = next_id
        next_id += 1
        for d in parents:
            for mset in d.values():
                mset.difference_update(chosen)

    rem = np.where(child == 0)[0]
    if rem.size > 0 and all_in_clusters:
        K = next_id - 1
        if K == 0:
            return p1.copy()
        Z = np.zeros((n, K), dtype=float)
        assigned = np.where(child > 0)[0]
        Z[assigned, child[assigned] - 1] = 1.0
        counts = np.maximum(Z.sum(axis=0), 1.0)
        aff = (abscor[rem] @ Z) / counts[None, :]
        child[rem] = np.argmax(aff, axis=1).astype(int) + 1
    return child


def _mutate(
    ind: np.ndarray,
    g_max: int,
    all_in_clusters: bool,
    intensity: float,
    rng: np.random.Generator,
    abscor: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Structure-aware mutation combining split, merge, coverage shift, and flips."""
    out = ind.copy()
    clusters = [int(c) for c in np.unique(out) if c > 0]
    K = len(clusters)
    r = rng.random()

    if r < 0.25 and K >= 3:
        # Merge two clusters
        a, b = rng.choice(clusters, size=2, replace=False)
        out[out == b] = a
        return out
    if r < 0.50 and K < g_max and K >= 1:
        # Split a cluster of size >= 4 (farthest-pair on |R| if available, else random bisection)
        big = [c for c in clusters if int(np.sum(out == c)) >= 4]
        if big:
            c = int(rng.choice(big))
            idx = np.where(out == c)[0]
            new_c = max(clusters) + 1
            if abscor is not None and idx.size >= 6:
                sub = abscor[np.ix_(idx, idx)]
                flat = int(np.argmin(sub))
                u, v = divmod(flat, idx.size)
                if u != v:
                    out[idx[sub[v] > sub[u]]] = new_c
                    return out
            half = rng.choice(idx, size=idx.size // 2, replace=False)
            out[half] = new_c
            return out
    if (not all_in_clusters) and r < 0.70:
        # Coverage shift: either evict a subset to 0 or re-attach unassigned elements
        if rng.random() < 0.5:
            assigned = np.where(out != 0)[0]
            if assigned.size > 6:
                frac = rng.uniform(0.05, 0.25)
                drop = rng.choice(assigned, size=max(1, int(frac * assigned.size)), replace=False)
                out[drop] = 0
                return out
        else:
            unassigned = np.where(out == 0)[0]
            if unassigned.size > 0 and clusters:
                frac = rng.uniform(0.10, 0.40)
                add = rng.choice(unassigned, size=max(1, int(frac * unassigned.size)), replace=False)
                out[add] = rng.choice(clusters, size=add.size)
                return out

    # Standard per-gene reassignment
    low = 1 if all_in_clusters else 0
    hi = min(g_max, max(K + 1, 2))
    mask = rng.random(out.size) < intensity
    n_flip = int(np.sum(mask))
    if n_flip:
        out[mask] = rng.integers(low, max(low + 1, hi) + 1, size=n_flip)
    return out


# --------------------------------------------------------------------------- #
# NSGA-II support (vectorized sorting, deduplication, knee selection)
# --------------------------------------------------------------------------- #
def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if objective vector ``a`` Pareto-dominates ``b`` (maximization)."""
    return bool(np.all(a >= b) and np.any(a > b))


def _sanitize_objectives(objectives: np.ndarray) -> np.ndarray:
    """Replace non-finite maximization objectives (-inf / nan) with a finite floor."""
    obj = np.asarray(objectives, dtype=float)
    if np.all(np.isfinite(obj)):
        return obj
    safe = obj.copy()
    finite = np.isfinite(safe)
    floor = float(np.min(safe[finite])) - 1e6 if np.any(finite) else -1e12
    safe[~finite] = floor
    return safe


def _fast_non_dominated_sort(objectives: np.ndarray) -> List[List[int]]:
    """Partition indices into Pareto fronts (objectives are maximized, vectorized)."""
    safe = _sanitize_objectives(objectives)
    n = safe.shape[0]
    if n == 0:
        return []
    ge = (safe[:, None, :] >= safe[None, :, :]).all(axis=2)
    gt = (safe[:, None, :] > safe[None, :, :]).any(axis=2)
    dom = ge & gt
    dom_count = dom.sum(axis=0).astype(int)

    fronts: List[List[int]] = []
    current = np.where(dom_count == 0)[0].tolist()
    while current:
        fronts.append(current)
        nxt: List[int] = []
        for p in current:
            dominated_q = np.where(dom[p])[0]
            dom_count[dominated_q] -= 1
            for q in dominated_q:
                if dom_count[q] == 0:
                    nxt.append(int(q))
        current = nxt
    return fronts


def _crowding_distance(objectives: np.ndarray, front: List[int]) -> np.ndarray:
    """Crowding distance for the members of a single front."""
    safe = _sanitize_objectives(objectives)
    m = safe.shape[1]
    k = len(front)
    dist = np.zeros(k, dtype=float)
    if k <= 2:
        dist[:] = np.inf
        return dist
    pts = safe[front]
    for col in range(m):
        order = np.argsort(pts[:, col])
        dist[order[0]] = dist[order[-1]] = np.inf
        vmin, vmax = pts[order[0], col], pts[order[-1], col]
        span = vmax - vmin
        if span <= 1e-12:
            continue
        for idx in range(1, k - 1):
            dist[order[idx]] += (pts[order[idx + 1], col] - pts[order[idx - 1], col]) / span
    return dist


def _deduplicate_population(
    pop: List[np.ndarray],
    objs: np.ndarray,
    obj_tol: float = 1e-8,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Remove identical partitions (up to cluster-ID permutation) and identical points."""
    seen_keys = set()
    kept_idx: List[int] = []
    kept_objs: List[np.ndarray] = []
    for i, ind in enumerate(pop):
        key = canonical_labels(ind).tobytes()
        if key in seen_keys:
            continue
        o = objs[i]
        if np.all(np.isfinite(o)) and any(np.all(np.abs(o - ko) < obj_tol) for ko in kept_objs):
            continue
        seen_keys.add(key)
        kept_idx.append(i)
        if np.all(np.isfinite(o)):
            kept_objs.append(o)
    return [pop[i] for i in kept_idx], objs[kept_idx]


def _pareto_consensus_partition(
    pareto_pop: List[np.ndarray],
    norm_objs: np.ndarray,
    g_max: int,
    all_in_clusters: bool,
    min_module_size: int = 1,
    n_neighbors: int = 7,
) -> np.ndarray:
    """Label-free hard partition from the co-association matrix of the knee neighborhood."""
    m = len(pareto_pop)
    if m == 1:
        return pareto_pop[0].copy()
    d_utopia = np.linalg.norm(1.0 - norm_objs, axis=1)
    nb_k = min(m, max(3, n_neighbors))
    nb_idx = np.argsort(d_utopia)[:nb_k]

    n = pareto_pop[0].size
    coassoc = np.zeros((n, n), dtype=float)
    assign_freq = np.zeros(n, dtype=float)
    k_vals = []
    for idx in nb_idx:
        lab = pareto_pop[int(idx)]
        assigned = lab > 0
        assign_freq += assigned.astype(float)
        uniq = [int(c) for c in np.unique(lab) if c > 0]
        if uniq:
            k_vals.append(len(uniq))
        same = (lab[:, None] == lab[None, :]) & (lab[:, None] > 0)
        coassoc += same.astype(float)

    coassoc /= float(nb_k)
    assign_freq /= float(nb_k)
    np.fill_diagonal(coassoc, 1.0)

    if all_in_clusters:
        keep_mask = np.ones(n, dtype=bool)
    else:
        keep_mask = assign_freq >= 0.5
        if int(keep_mask.sum()) < 4:
            return pareto_pop[int(nb_idx[0])].copy()

    sub_idx = np.where(keep_mask)[0]
    k_med = int(round(float(np.median(k_vals)))) if k_vals else 2
    k_med = max(2, min(g_max, k_med, sub_idx.size))
    dist = np.clip(1.0 - coassoc[np.ix_(sub_idx, sub_idx)], 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    Z = linkage(squareform(dist, checks=False), method="average")
    sub_lab = fcluster(Z, t=k_med, criterion="maxclust").astype(int)

    out = np.zeros(n, dtype=int)
    out[sub_idx] = sub_lab
    if not all_in_clusters:
        mmin = max(2, min_module_size)
        uniq, cnts = np.unique(out, return_counts=True)
        for u, c in zip(uniq, cnts):
            if u > 0 and c < mmin:
                out[out == u] = 0
    if not np.any(out > 0):
        return pareto_pop[int(nb_idx[0])].copy()
    return np.asarray(consolidate_labels(out), dtype=int)


def _select_pareto_representative(
    pareto_pop: List[np.ndarray],
    front_obj: np.ndarray,
    metrics: Sequence[MetricSpec],
    config: GAConfig,
    abscor: Optional[np.ndarray],
) -> Tuple[np.ndarray, float]:
    """Select one representative partition from a maximization Pareto front (100% label-free)."""
    safe = _sanitize_objectives(front_obj)
    m = safe.shape[0]
    if m == 1:
        return pareto_pop[0], 1.0

    lo = safe.min(axis=0)
    hi = safe.max(axis=0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    U = (safe - lo) / span

    method = config.knee.lower()
    if method not in _KNEE_METHODS:
        raise ValueError(f"Unknown knee selector {config.knee!r}. Choose from {_KNEE_METHODS}")

    names = [s.name for s in metrics]
    if method == "utopia_bg" and abscor is not None and len(names) == 2 and set(names) == {"cohesion", "coverage"}:
        coh_col = 0 if names[0] == "cohesion" else 1
        cov_col = 1 - coh_col
        f_coh = safe[:, coh_col]
        f_cov = safe[:, cov_col]
        r0_trim = estimate_background_correlation(abscor, method="trim70")
        lo_coh = min(r0_trim, float(f_coh.min()))
        p_full = pareto_pop[int(np.argmax(f_cov))]
        A0 = abscor.copy()
        np.fill_diagonal(A0, 0.0)
        a_gene = np.zeros(A0.shape[0], dtype=float)
        for c in np.unique(p_full):
            if c <= 0:
                continue
            ix = np.where(p_full == c)[0]
            if ix.size >= 2:
                a_gene[ix] = A0[np.ix_(ix, ix)].sum(axis=1) / float(ix.size - 1)
        hi_coh = max(float(np.quantile(a_gene, 0.90)), float(f_coh.min()) + 1e-3, lo_coh + 1e-3)
        U_bg = np.empty_like(U)
        U_bg[:, coh_col] = np.clip((f_coh - lo_coh) / max(hi_coh - lo_coh, 1e-6), 0.0, 1.0)
        U_bg[:, cov_col] = np.clip(f_cov, 0.0, 1.0)
        dists = np.linalg.norm(1.0 - U_bg, axis=1)
        idx = int(np.argmin(dists))
        return pareto_pop[idx], float(-dists[idx])

    if method == "kneedle" and safe.shape[1] == 2:
        order = np.argsort(U[:, 0])
        Us = U[order]
        p0, p1 = Us[0], Us[-1]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        chord = float(np.hypot(dx, dy))
        if chord <= 1e-12:
            local = m // 2
        else:
            d_perp = (dx * (Us[:, 1] - p0[1]) - dy * (Us[:, 0] - p0[0])) / chord
            local = int(order[int(np.argmax(d_perp))])
        return pareto_pop[local], float(U[local].sum())

    if method == "consensus":
        cons = _pareto_consensus_partition(
            pareto_pop, U, config.g_max, config.all_in_clusters, config.min_module_size
        )
        return cons, float(-np.min(np.linalg.norm(1.0 - U, axis=1)))

    # Default: "utopia" -- minimum L2 distance to Utopia (1, ..., 1)
    dists = np.linalg.norm(1.0 - U, axis=1)
    idx = int(np.argmin(dists))
    return pareto_pop[idx], float(-dists[idx])


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def evolve(X, cor, metrics: Sequence[MetricSpec], config: GAConfig,
           seeds: Optional[Sequence[np.ndarray]] = None,
           unassigned_penalty: float = 0.0) -> GAResult:
    """Run the genetic algorithm and return the best partition found."""
    if not metrics:
        raise ValueError("At least one metric must be provided")
    n = X.shape[0] if X is not None else cor.shape[0]
    rng = np.random.default_rng(config.seed)
    evaluator = _Evaluator(metrics, X, cor, unassigned_penalty)

    metric_names = [m.name for m in metrics]
    all_cor_metrics = (cor is not None) and all(m.needs == "cor" for m in metrics)
    abscor = np.abs(np.asarray(cor, dtype=float)) if cor is not None else None
    if abscor is not None:
        abscor = abscor.copy()
        np.fill_diagonal(abscor, 1.0)

    # Memetic local-search setup (single-objective and multi-objective)
    refine = (lambda labels: labels)
    mo_refiner: Optional[MultiObjectiveCorrelationRefiner] = None
    if config.local_search and cor is not None:
        cor_arr = np.asarray(cor, dtype=float)
        if config.mode == "nsga2" and MultiObjectiveCorrelationRefiner.supports(
            metric_names, config.all_in_clusters
        ):
            mo_refiner = MultiObjectiveCorrelationRefiner(
                abscor,
                metric_names,
                g_max=config.g_max,
                all_in_clusters=config.all_in_clusters,
                min_module_size=config.min_module_size,
            )
        elif config.mode != "nsga2" and len(metric_names) == 1 and CorrelationRefiner.supports(metric_names):
            refiner = CorrelationRefiner(
                abscor,
                metric_names[0],
                evaluator.n_samples,
                config.g_max,
                config.all_in_clusters,
                min_module_size=config.min_module_size,
            )
            refine = refiner.refine
        elif config.mode != "nsga2" and len(metric_names) == 1 and FactorRefiner.supports(metric_names):
            refiner = FactorRefiner(
                cor_arr,
                metric_names[0],
                evaluator.n_samples,
                config.g_max,
                config.all_in_clusters,
            )
            refine = refiner.refine

    # --- initial population ------------------------------------------------ #
    population: List[np.ndarray] = []
    if seeds:
        for s in seeds:
            if s.size == n:
                population.append(
                    repair(s, config.g_max, config.all_in_clusters, rng, config.min_module_size)
                )

    # Only run Euclidean k-means when at least one target consumes X; for pure
    # correlation objectives Euclidean k-means splits anti-correlated modules
    # and wastes time on high-dimensional expression matrices.
    needs_x = any(m.needs == "X" for m in metrics)
    if config.kmeans_restarts > 0 and X is not None and needs_x:
        for s in kmeans_seeds(X, config.g_max, rng, restarts=config.kmeans_restarts):
            population.append(
                repair(s, config.g_max, config.all_in_clusters, rng, config.min_module_size)
            )

    if cor is not None:
        cor_seeds = correlation_seeds(
            cor, config.g_max, include_tom=all_cor_metrics, include_weighted=all_cor_metrics
        )
        # Keep seed count bounded within population_size while spanning 2..g_max
        max_cor_seeds = max(12, (config.population_size * 2) // 3)
        if len(cor_seeds) > max_cor_seeds:
            idx_pick = np.linspace(0, len(cor_seeds) - 1, max_cor_seeds, dtype=int)
            cor_seeds = [cor_seeds[int(i)] for i in idx_pick]
        for s in cor_seeds:
            population.append(
                repair(s, config.g_max, config.all_in_clusters, rng, config.min_module_size)
            )
        if (not config.all_in_clusters) and abscor is not None:
            for ps in coverage_pruned_seeds(abscor, cor_seeds):
                population.append(
                    repair(ps, config.g_max, config.all_in_clusters, rng, config.min_module_size)
                )

    n_structured_seeds = min(len(population), config.population_size)
    while len(population) < config.population_size:
        population.append(random_partition(n, config.g_max, config.all_in_clusters, rng))
    population = population[: config.population_size]

    if config.mode == "nsga2":
        return _run_nsga2(
            population,
            evaluator,
            metrics,
            config,
            rng,
            abscor=abscor,
            mo_refiner=mo_refiner,
            n_structured_seeds=n_structured_seeds,
        )

    # Single-objective / weighted memetic refinement with canonical cache
    refined_cache: Dict[bytes, np.ndarray] = {}

    def refine_cached(ind: np.ndarray) -> np.ndarray:
        key = canonical_labels(ind).tobytes()
        hit = refined_cache.get(key)
        if hit is not None:
            return hit.copy()
        out = refine(ind)
        out_key = canonical_labels(out).tobytes()
        refined_cache[key] = out
        refined_cache[out_key] = out
        return out.copy()

    if config.local_search and cor is not None and (
        (len(metric_names) == 1 and CorrelationRefiner.supports(metric_names))
        or (len(metric_names) == 1 and FactorRefiner.supports(metric_names))
    ):
        for i in range(n_structured_seeds):
            population[i] = refine_cached(population[i])
        use_memetic = True
    else:
        use_memetic = False

    return _run_weighted(
        population,
        evaluator,
        config,
        rng,
        refine_cached=refine_cached,
        use_memetic=use_memetic,
        abscor=abscor,
    )


def _run_weighted(
    population: List[np.ndarray],
    evaluator: _Evaluator,
    config: GAConfig,
    rng: np.random.Generator,
    refine_cached=lambda labels: labels,
    use_memetic: bool = False,
    abscor: Optional[np.ndarray] = None,
) -> GAResult:
    history = []
    fits = np.array([evaluator.weighted_fitness(ind) for ind in population])
    memetic_budget = max(4, min(10, config.elitism * 2)) if use_memetic else 0

    for gen in range(config.generations):
        # Refine and deduplicate elites so distinct top basins survive (fixing
        # both elite cloning and the stale-parent fitness bug).
        order = np.argsort(fits)[::-1]
        elites: List[np.ndarray] = []
        elite_keys = set()
        for idx in order:
            cand = refine_cached(population[int(idx)]) if use_memetic else population[int(idx)]
            if use_memetic and not np.array_equal(cand, population[int(idx)]):
                population[int(idx)] = cand
                fits[int(idx)] = evaluator.weighted_fitness(cand)
            ckey = canonical_labels(cand).tobytes()
            if ckey not in elite_keys:
                elite_keys.add(ckey)
                elites.append(cand.copy())
                if len(elites) >= config.elitism:
                    break
        if not elites:
            elites.append(population[int(order[0])].copy())

        # Produce offspring via module-preserving crossover & structural mutation
        offspring: List[np.ndarray] = []
        refined_this_gen = 0
        seen_offspring = set(elite_keys)
        while len(offspring) < config.population_size - len(elites):
            p1 = _tournament(population, fits, config.tournament_size, rng)
            p2 = _tournament(population, fits, config.tournament_size, rng)
            if rng.random() < config.crossover_prob:
                if abscor is not None and rng.random() < 0.65:
                    children = [
                        _gpx_crossover(p1, p2, abscor, config.g_max, config.all_in_clusters, rng),
                        _gpx_crossover(p2, p1, abscor, config.g_max, config.all_in_clusters, rng),
                    ]
                else:
                    c1, c2 = _hungarian_crossover(p1, p2, config.g_max, config.all_in_clusters, rng)
                    children = [c1, c2]
            else:
                children = [p1.copy(), p2.copy()]

            for child in children:
                if rng.random() < config.mutation_prob:
                    child = _mutate(
                        child,
                        config.g_max,
                        config.all_in_clusters,
                        config.mutation_intensity,
                        rng,
                        abscor=abscor,
                    )
                child = repair(
                    child, config.g_max, config.all_in_clusters, rng, config.min_module_size
                )
                if refined_this_gen < memetic_budget:
                    ckey = canonical_labels(child).tobytes()
                    if ckey not in seen_offspring:
                        seen_offspring.add(ckey)
                        child = refine_cached(child)
                        refined_this_gen += 1
                offspring.append(child)
                if len(offspring) >= config.population_size - len(elites):
                    break

        population = elites + offspring
        fits = np.array([evaluator.weighted_fitness(ind) for ind in population])

        best = float(np.max(fits))
        record = {
            "gen": gen,
            "max": best,
            "avg": float(np.mean(fits)),
            "min": float(np.min(fits)),
        }
        history.append(record)
        if config.verbose:
            print(f"gen {gen:4d} | best {best:.4f} | avg {record['avg']:.4f}")

    best_idx = int(np.argmax(fits))
    best_labels = refine_cached(population[best_idx]) if use_memetic else population[best_idx]
    best_fit = evaluator.weighted_fitness(best_labels)
    if best_fit < fits[best_idx]:
        best_labels, best_fit = population[best_idx], float(fits[best_idx])
    best_labels = np.asarray(consolidate_labels(best_labels), dtype=int)
    return GAResult(
        labels=best_labels,
        scores=evaluator.named_scores(best_labels),
        fitness=float(best_fit),
        history=history,
    )


def _tournament(population, fits, k, rng) -> np.ndarray:
    contenders = rng.integers(0, len(population), size=k)
    best = contenders[int(np.argmax(fits[contenders]))]
    return population[best].copy()


def _select_nsga2_generation(
    c_pop: List[np.ndarray],
    c_objs: np.ndarray,
    target_n: int,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate, sort into non-dominated fronts, and select up to ``target_n``."""
    u_pop, u_objs = _deduplicate_population(c_pop, c_objs)
    fronts = _fast_non_dominated_sort(u_objs)
    sel_idx: List[int] = []
    ranks = np.zeros(len(u_pop), dtype=int)
    cds = np.zeros(len(u_pop), dtype=float)
    for r, front in enumerate(fronts):
        cd = _crowding_distance(u_objs, front)
        for pos, val in enumerate(front):
            ranks[val] = r
            cds[val] = cd[pos]
        if len(sel_idx) + len(front) <= target_n:
            sel_idx.extend(front)
        else:
            need = target_n - len(sel_idx)
            order = np.argsort(-cd)
            sel_idx.extend([front[int(o)] for o in order[:need]])
            break
    return [u_pop[i] for i in sel_idx], u_objs[sel_idx], ranks[sel_idx], cds[sel_idx]


def _run_nsga2(
    population: List[np.ndarray],
    evaluator: _Evaluator,
    metrics: Sequence[MetricSpec],
    config: GAConfig,
    rng: np.random.Generator,
    abscor: Optional[np.ndarray] = None,
    mo_refiner: Optional[MultiObjectiveCorrelationRefiner] = None,
    n_structured_seeds: int = 0,
) -> GAResult:
    weights = np.array([m.weight for m in metrics])

    def objectives_of(pop: Sequence[np.ndarray]) -> np.ndarray:
        return np.array([evaluator.raw_scores(ind) * weights for ind in pop], dtype=float)

    def get_spans(arr: np.ndarray) -> Tuple[float, float]:
        safe = _sanitize_objectives(arr)
        return max(float(np.ptp(safe[:, 0])), 1e-6), max(float(np.ptp(safe[:, 1])), 1e-6)

    mo_cache: Dict[Tuple[bytes, int], np.ndarray] = {}
    n_weights = min(21, max(5, config.population_size // 2))
    w_grid = np.linspace(0.0, 1.0, n_weights)

    # Initial memetic weight-grid sweep across structured seeds when supported
    if mo_refiner is not None and n_structured_seeds > 0:
        seed_slice = population[:n_structured_seeds]
        seed_objs = objectives_of(seed_slice)
        span0, span1 = get_spans(seed_objs)
        swept: List[np.ndarray] = []
        for wi, w in enumerate(w_grid):
            s0 = float(w) / span0
            s1 = float(1.0 - w) / span1
            best_i = int(np.argmax(s0 * seed_objs[:, 0] + s1 * seed_objs[:, 1]))
            base = seed_slice[best_i]
            key = (canonical_labels(base).tobytes(), wi)
            ref = mo_refiner.refine(base, s0, s1)
            mo_cache[key] = ref
            mo_cache[(canonical_labels(ref).tobytes(), wi)] = ref
            swept.append(ref)
        population = list(seed_slice) + swept + population[n_structured_seeds:]

    history = []
    obj = objectives_of(population)
    population, obj, ranks, cds = _select_nsga2_generation(
        population, obj, config.population_size
    )

    for gen in range(config.generations):
        if mo_refiner is not None:
            f0_mask = ranks == 0
            span0, span1 = get_spans(obj[f0_mask]) if int(np.sum(f0_mask)) >= 2 else get_spans(obj)
            offspring = _make_mo_memetic_offspring(
                population,
                ranks,
                cds,
                w_grid,
                span0,
                span1,
                mo_refiner,
                mo_cache,
                abscor,
                config,
                rng,
            )
        else:
            offspring = _make_offspring(population, ranks, cds, config, rng, abscor=abscor)

        off_obj = objectives_of(offspring)
        combined = population + offspring
        obj_combined = np.vstack([obj, off_obj]) if len(offspring) else obj
        population, obj, ranks, cds = _select_nsga2_generation(
            combined, obj_combined, config.population_size
        )

        f0 = np.where(ranks == 0)[0]
        if f0.size == 0:
            f0 = np.arange(len(population))
        record = {
            "gen": gen,
            "front_size": int(f0.size),
            "best_per_obj": obj[f0].max(axis=0).tolist(),
        }
        history.append(record)
        if config.verbose:
            print(f"gen {gen:4d} | front {int(f0.size)} | best {record['best_per_obj']}")

    # Deduplicated final Pareto front sorted by objective 0 ascending
    fronts = _fast_non_dominated_sort(obj)
    front0 = fronts[0] if fronts else list(range(len(population)))
    f0_objs = obj[front0]
    order = np.argsort(_sanitize_objectives(f0_objs)[:, 0])
    pareto_pop = [
        np.asarray(consolidate_labels(population[front0[int(o)]]), dtype=int) for o in order
    ]
    pareto_objs = f0_objs[order]

    pareto = [
        {"labels": lab, "scores": evaluator.named_scores(lab)} for lab in pareto_pop
    ]
    rep_labels, rep_fit = _select_pareto_representative(
        pareto_pop, pareto_objs, metrics, config, abscor
    )
    rep_labels = np.asarray(consolidate_labels(rep_labels), dtype=int)

    return GAResult(
        labels=rep_labels,
        scores=evaluator.named_scores(rep_labels),
        fitness=float(rep_fit),
        history=history,
        pareto_front=pareto,
    )


def _crowded_tournament(
    population: List[np.ndarray],
    ranks: np.ndarray,
    cds: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n_pop = len(population)
    if n_pop == 1:
        return population[0]
    a, b = rng.integers(0, n_pop, size=2)
    if ranks[a] != ranks[b]:
        return population[int(a)] if ranks[a] < ranks[b] else population[int(b)]
    return population[int(a)] if cds[a] >= cds[b] else population[int(b)]


def _make_mo_memetic_offspring(
    population: List[np.ndarray],
    ranks: np.ndarray,
    cds: np.ndarray,
    w_grid: np.ndarray,
    span0: float,
    span1: float,
    mo_refiner: MultiObjectiveCorrelationRefiner,
    mo_cache: Dict[Tuple[bytes, int], np.ndarray],
    abscor: Optional[np.ndarray],
    config: GAConfig,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Generate scalarized memetic offspring across the weight grid for NSGA-II."""
    offspring: List[np.ndarray] = []
    for wi, w in enumerate(w_grid):
        p1 = _crowded_tournament(population, ranks, cds, rng)
        p2 = _crowded_tournament(population, ranks, cds, rng)
        if rng.random() < config.crossover_prob:
            c1, c2 = _hungarian_crossover(p1, p2, config.g_max, config.all_in_clusters, rng)
            child = c1 if rng.random() < 0.5 else c2
        else:
            child = p1.copy()
        child = _mutate(
            child, config.g_max, config.all_in_clusters, config.mutation_intensity, rng, abscor=abscor
        )
        key = (canonical_labels(child).tobytes(), wi)
        cached = mo_cache.get(key)
        if cached is not None:
            ref = cached.copy()
        else:
            s0 = float(w) / span0
            s1 = float(1.0 - w) / span1
            ref = mo_refiner.refine(child, s0, s1)
            mo_cache[key] = ref
            mo_cache[(canonical_labels(ref).tobytes(), wi)] = ref
        if int(ref.max()) == 0:
            ref = repair(ref, config.g_max, config.all_in_clusters, rng, config.min_module_size)
        elif np.unique(ref[ref > 0]).size > config.g_max:
            ref = repair(ref, config.g_max, config.all_in_clusters, rng, config.min_module_size)
        offspring.append(ref)
    return offspring


def _make_offspring(
    population: List[np.ndarray],
    ranks: np.ndarray,
    cds: np.ndarray,
    config: GAConfig,
    rng: np.random.Generator,
    abscor: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Generate an offspring population for NSGA-II via crowded binary tournaments."""
    offspring: List[np.ndarray] = []
    target = max(2, config.population_size)
    while len(offspring) < target:
        p1 = _crowded_tournament(population, ranks, cds, rng)
        p2 = _crowded_tournament(population, ranks, cds, rng)
        if rng.random() < config.crossover_prob:
            c1, c2 = _hungarian_crossover(p1, p2, config.g_max, config.all_in_clusters, rng)
        else:
            c1, c2 = p1.copy(), p2.copy()
        for child in (c1, c2):
            if rng.random() < config.mutation_prob:
                child = _mutate(
                    child,
                    config.g_max,
                    config.all_in_clusters,
                    config.mutation_intensity,
                    rng,
                    abscor=abscor,
                )
            child = repair(child, config.g_max, config.all_in_clusters, rng, config.min_module_size)
            offspring.append(child)
            if len(offspring) >= target:
                break
    return offspring
