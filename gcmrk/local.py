"""Memetic local search for correlation-family objectives (single- and multi-objective).

The genetic operators (crossover, mutation) explore the partition space globally
but coarsely; on their own they leave the optimizer short of the optimum, even
when the seed is a good hierarchical clustering.  This module provides fast,
pure-NumPy vectorized hill-climbers that reassign elements (including moving
into and out of the unassigned background class ``0`` when permitted), perform
exact ``O(K^2)`` pairwise cluster merges, propose 2-way cluster splits up to
``g_max``, and optionally evict micro-clusters smaller than ``min_module_size``.
"""

from __future__ import annotations

from math import isfinite as _isfinite, log as _log
from typing import Sequence, Tuple

import numpy as np

from .metrics import (
    BG_METRICS,
    FACTOR_METRICS,
    _PERFECT_FIT_CAP,
    _factor_block_term,
    _resolve_r0,
    bg_r0_spec,
    factor_rank,
)
from .partition import canonical_labels, consolidate_labels

__all__ = ["CorrelationRefiner", "MultiObjectiveCorrelationRefiner", "FactorRefiner"]

_SINGLE_COR_BASES = (
    "loglik",
    "loglik_bic",
    "loglik_aic",
    "cohesion",
    "loglik_bg",
    "loglik_bg_exact",
    "loglik_bg_bic",
    "loglik_bg_aic",
)


def _term(ns: int, cs: float) -> float:
    """Single-cluster contribution to the (pre-0.5) correlation log-likelihood."""
    if ns <= 1:
        return 0.0
    denom = float(ns) * ns - cs
    if denom <= 0.0 or cs <= 0.0:
        return _PERFECT_FIT_CAP
    try:
        log_term = _log(ns / cs) + (ns - 1) * _log((float(ns) * ns - ns) / denom)
    except (ValueError, ZeroDivisionError):
        return _PERFECT_FIT_CAP
    if _isfinite(log_term):
        return log_term
    return _PERFECT_FIT_CAP


def _term_vec(ns: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """Branchless vectorized ``_term`` over an array of clusters."""
    ns_f = ns.astype(np.float64)
    m = np.maximum(ns_f, 2.0)
    denom = ns_f * ns_f - cs
    r = np.clip((cs - ns_f) / (m * (m - 1.0)), 0.0, 1.0 - 1e-12)
    lt = -np.log(1.0 + (m - 1.0) * r) - (m - 1.0) * np.log(1.0 - r)
    lt = np.where((denom <= 0.0) | (cs <= 0.0) | (~np.isfinite(lt)), _PERFECT_FIT_CAP, lt)
    return np.where(ns_f > 1.0, lt, 0.0)


class CorrelationRefiner:
    """Vectorized greedy local search (+ merge/split/evict) for correlation objectives.

    Supports ``loglik``, ``loglik_bic``, ``loglik_aic``, ``cohesion``, and the
    background-aware family ``loglik_bg``, ``loglik_bg_exact``,
    ``loglik_bg_bic``, ``loglik_bg_aic`` (with optional ``@r0`` suffix).
    """

    def __init__(
        self,
        abscor: np.ndarray,
        metric_name: str,
        n_samples: int,
        g_max: int,
        all_in_clusters: bool,
        max_pass: int = 25,
        min_module_size: int = 1,
    ):
        A = np.abs(np.asarray(abscor, dtype=np.float64)).copy()
        np.fill_diagonal(A, 1.0)
        self.A = A
        W = A.copy()
        np.fill_diagonal(W, 0.0)
        self.W = W
        self.n = A.shape[0]
        self.g_max = int(g_max)
        self.all_in_clusters = bool(all_in_clusters)
        self.max_pass = int(max_pass)
        self.min_module_size = max(1, int(min_module_size))
        self.d = int(n_samples)
        self.metric_name = metric_name

        base = metric_name.partition("@")[0]
        self.base = base
        if base not in _SINGLE_COR_BASES:
            raise ValueError(f"local search not defined for metric {metric_name!r}")

        self.r0 = 0.0
        self.half_log_1mr0 = 0.0
        if base in BG_METRICS:
            self.r0 = _resolve_r0(self.A, bg_r0_spec(metric_name))
            self.half_log_1mr0 = 0.5 * _log(1.0 - self.r0) if self.r0 > 0.0 else 0.0

        if base == "loglik":
            self.alpha, self.beta = 1.0, 0.0
        elif base == "loglik_bic":
            self.alpha, self.beta = 2.0 * self.d, float(_log(max(self.d, 2)))
        elif base == "loglik_aic":
            self.alpha, self.beta = 2.0 * self.d, 2.0
        elif base == "cohesion":
            self.alpha, self.beta = 1.0, 0.0
        elif base in ("loglik_bg", "loglik_bg_exact"):
            self.alpha, self.beta = 1.0, 0.0
        elif base == "loglik_bg_bic":
            self.alpha, self.beta = 2.0 * self.d, float(_log(max(self.d, 2)))
        elif base == "loglik_bg_aic":
            self.alpha, self.beta = 2.0 * self.d, 2.0

    @staticmethod
    def supports(metric_names: Sequence[str]) -> bool:
        return bool(metric_names) and all(
            m.partition("@")[0] in _SINGLE_COR_BASES for m in metric_names
        )

    def _cluster_terms_vec(self, ns: np.ndarray, W_s: np.ndarray) -> np.ndarray:
        """Per-cluster additive contribution (before global penalty/normalization)."""
        ns_f = ns.astype(np.float64)
        cs = ns_f + W_s
        base = self.base
        if base in ("loglik", "loglik_bic", "loglik_aic"):
            return 0.5 * self.alpha * _term_vec(ns_f, cs) - self.beta * (ns_f >= 2.0).astype(np.float64)
        if base == "cohesion":
            return np.where(ns_f >= 2.0, W_s / np.maximum(ns_f - 1.0, 1.0), 0.0)
        if base == "loglik_bg":
            t = 0.5 * _term_vec(ns_f, cs) + ns_f * self.half_log_1mr0
            return np.where(ns_f >= 2.0, t, np.where(ns_f == 1.0, self.half_log_1mr0, 0.0))
        # Exact background-referenced LLR family
        valid = ns_f >= 2.0
        denom_pairs = np.maximum(ns_f * (ns_f - 1.0), 1.0)
        r_bar = np.clip(W_s / denom_pairs, 0.0, 1.0 - 1e-12)
        r0 = self.r0
        a0 = 1.0 + (ns_f - 1.0) * r0
        a1 = 1.0 + (ns_f - 1.0) * r_bar
        b0 = 1.0 - r0
        b1 = 1.0 - r_bar
        t_ex = 0.5 * (
            np.log(a0 / a1)
            + (ns_f - 1.0) * np.log(b0 / b1)
            + (a1 / a0)
            + (ns_f - 1.0) * (b1 / b0)
            - ns_f
        )
        t_raw = np.where(valid & (r_bar > r0), t_ex, np.where(ns_f == 1.0, -1e-6, 0.0))
        return self.alpha * t_raw - self.beta * valid.astype(np.float64)

    def _score_from_stats(self, n_c: np.ndarray, W_c: np.ndarray) -> float:
        """Maximized objective score from cluster counts ``n_c[0..K]`` and internal weights ``W_c[0..K]``."""
        if n_c.size <= 1:
            return -1e18
        ns = n_c[1:]
        Ws = W_c[1:]
        k_coh = int(np.sum(ns >= 2))
        if self.all_in_clusters and int(np.sum(ns > 0)) < 2:
            return -1e18
        if self.base in ("loglik_bic", "loglik_aic", "loglik_bg_bic", "loglik_bg_aic") and k_coh < 1:
            return -1e18
        terms = self._cluster_terms_vec(ns, Ws)
        if self.base == "cohesion":
            n_coh = int(np.sum(ns[ns >= 2]))
            return (float(terms.sum()) / float(n_coh)) if n_coh >= 2 else 0.0
        return float(terms.sum())

    def _compute_stats(self, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        K = int(labels.max()) if labels.size else 0
        n_c = np.bincount(labels, minlength=K + 1).astype(np.int64)
        W_c = np.zeros(K + 1, dtype=np.float64)
        for s in range(1, K + 1):
            if n_c[s] >= 2:
                idx = np.where(labels == s)[0]
                W_c[s] = float(self.W[np.ix_(idx, idx)].sum())
        return n_c, W_c

    def _single_gene_sweeps(self, labels: np.ndarray, max_passes: int) -> Tuple[np.ndarray, float]:
        lab = canonical_labels(labels)
        K = int(lab.max()) if lab.size else 0
        if K == 0 or (self.all_in_clusters and K < 2):
            n_c, W_c = self._compute_stats(lab)
            return lab, self._score_from_stats(n_c, W_c)

        n = self.n
        W = self.W
        allow_bg = not self.all_in_clusters
        is_coh = self.base == "cohesion"
        needs_coh_cluster = self.base in ("loglik_bic", "loglik_aic", "loglik_bg_bic", "loglik_bg_aic")

        n_c, W_c = self._compute_stats(lab)
        Z = np.zeros((n, K + 1), dtype=np.float64)
        Z[np.arange(n), lab] = 1.0
        S_mat = W @ Z  # (n, K + 1)

        terms = np.zeros(K + 1, dtype=np.float64)
        terms[1:] = self._cluster_terms_vec(n_c[1:], W_c[1:])
        sum_t = float(terms[1:].sum())
        n_coh = int(np.sum(n_c[1:][n_c[1:] >= 2]))
        live = int(np.sum(n_c[1:] > 0))
        k_coh = int(np.sum(n_c[1:] >= 2))
        cur_score = (sum_t / float(n_coh) if n_coh >= 2 else 0.0) if is_coh else sum_t
        bs = np.arange(K + 1)

        for _ in range(max_passes):
            moved = 0
            for i in range(n):
                a = int(lab[i])
                if self.all_in_clusters and a == 0:
                    continue
                if self.all_in_clusters and a > 0 and n_c[a] == 1 and live <= 2:
                    continue
                if is_coh and self.all_in_clusters and a > 0 and n_c[a] <= 2:
                    continue

                w_i = S_mat[i]
                if a > 0:
                    na_old = int(n_c[a])
                    na_new = na_old - 1
                    Wa_new = max(float(W_c[a]) - 2.0 * float(w_i[a]), 0.0) if na_new >= 2 else 0.0
                    ta_new = float(self._cluster_terms_vec(np.array([na_new]), np.array([Wa_new]))[0])
                    dt_a = ta_new - float(terms[a])
                    d_live_a = -1 if na_new == 0 else 0
                    d_kcoh_a = (1 if na_new >= 2 else 0) - (1 if na_old >= 2 else 0)
                    dn_coh_a = -1 if na_old > 2 else (-2 if na_old == 2 else 0)
                else:
                    na_new = 0
                    Wa_new = 0.0
                    ta_new = 0.0
                    dt_a = 0.0
                    d_live_a = 0
                    d_kcoh_a = 0
                    dn_coh_a = 0

                nb_new = n_c + 1
                Wb_new = np.where((bs > 0) & (nb_new >= 2), np.maximum(W_c + 2.0 * w_i, 0.0), 0.0)
                tb_new = np.where(bs > 0, self._cluster_terms_vec(nb_new, Wb_new), 0.0)
                dt_b = tb_new - terms

                sum_t_cand = sum_t + dt_a + dt_b
                if is_coh:
                    dn_coh_b = np.where(bs > 0, np.where(n_c >= 2, 1, np.where(n_c == 1, 2, 0)), 0)
                    ncoh_cand = n_coh + dn_coh_a + dn_coh_b
                    cand = np.where(ncoh_cand >= 2, sum_t_cand / np.maximum(ncoh_cand, 1), -1e18)
                else:
                    cand = sum_t_cand

                # Enforce validity constraints
                empty_mask = n_c == 0
                empty_mask[0] = False
                cand[empty_mask] = -np.inf
                if not allow_bg:
                    cand[0] = -np.inf
                    if d_live_a == -1 and live <= 2:
                        cand[:] = -np.inf
                if needs_coh_cluster:
                    d_kcoh_b = np.where(bs > 0, (nb_new >= 2).astype(np.int64) - (n_c >= 2).astype(np.int64), 0)
                    bad_k = (k_coh + d_kcoh_a + d_kcoh_b) < 1
                    cand[bad_k] = -np.inf
                cand[a] = cur_score

                b = int(np.argmax(cand))
                if b != a and float(cand[b]) > cur_score + 1e-10:
                    if a > 0:
                        n_c[a] = na_new
                        W_c[a] = Wa_new
                        terms[a] = ta_new
                    else:
                        n_c[0] -= 1
                    if b > 0:
                        n_c[b] = int(nb_new[b])
                        W_c[b] = float(Wb_new[b])
                        terms[b] = float(tb_new[b])
                    else:
                        n_c[0] += 1
                    wi_col = W[:, i]
                    S_mat[:, a] -= wi_col
                    S_mat[:, b] += wi_col
                    lab[i] = b
                    sum_t = float(terms[1:].sum())
                    n_coh = int(np.sum(n_c[1:][n_c[1:] >= 2]))
                    live = int(np.sum(n_c[1:] > 0))
                    k_coh = int(np.sum(n_c[1:] >= 2))
                    cur_score = (sum_t / float(n_coh) if n_coh >= 2 else 0.0) if is_coh else sum_t
                    moved += 1
            if moved == 0:
                break
        return canonical_labels(lab), cur_score

    def _merge_sweeps(self, labels: np.ndarray, cur_score: float) -> Tuple[np.ndarray, float]:
        """Exact O(K^2) pairwise cluster merges when merging strictly improves the objective."""
        min_clusters = 2 if self.all_in_clusters else 1
        n = self.n
        W = self.W
        for _ in range(30):
            K = int(labels.max()) if labels.size else 0
            if K <= min_clusters:
                break
            n_c, W_c = self._compute_stats(labels)
            active = np.where(n_c[1:] > 0)[0] + 1
            if active.size <= min_clusters:
                break
            Z = np.zeros((n, K + 1), dtype=np.float64)
            Z[np.arange(n), labels] = 1.0
            W_cross = Z.T @ (W @ Z)

            base_terms = np.zeros(K + 1, dtype=np.float64)
            base_terms[1:] = self._cluster_terms_vec(n_c[1:], W_c[1:])
            sum_t_base = float(base_terms[1:].sum())

            m = active.size
            iu, ju = np.triu_indices(m, k=1)
            aa = active[iu]
            bb = active[ju]
            n_ab = n_c[aa] + n_c[bb]
            W_ab = W_c[aa] + W_c[bb] + 2.0 * W_cross[aa, bb]
            t_ab = self._cluster_terms_vec(n_ab, W_ab)
            sum_t_cand = sum_t_base - base_terms[aa] - base_terms[bb] + t_ab

            if self.base == "cohesion":
                n_coh_base = int(np.sum(n_c[1:][n_c[1:] >= 2]))
                old_coh = np.where(n_c[aa] >= 2, n_c[aa], 0) + np.where(n_c[bb] >= 2, n_c[bb], 0)
                new_coh = np.where(n_ab >= 2, n_ab, 0)
                ncoh_cand = n_coh_base - old_coh + new_coh
                scores = np.where(ncoh_cand >= 2, sum_t_cand / np.maximum(ncoh_cand, 1), -1e18)
            else:
                scores = sum_t_cand

            best_j = int(np.argmax(scores))
            if float(scores[best_j]) > cur_score + 1e-10:
                ma, mb = int(aa[best_j]), int(bb[best_j])
                labels = labels.copy()
                labels[labels == mb] = ma
                labels, cur_score = self._single_gene_sweeps(labels, max(5, self.max_pass // 2))
            else:
                break
        return labels, cur_score

    def _try_2way_split(self, labels: np.ndarray, cur_score: float) -> Tuple[np.ndarray, float, bool]:
        """Propose a 2-way farthest-pair correlation split of large clusters when ``K < g_max``."""
        uniq = [int(c) for c in np.unique(labels) if c > 0]
        if len(uniq) >= self.g_max:
            return labels, cur_score, False

        min_sub = max(2, self.min_module_size) if not self.all_in_clusters else 2
        cands = []
        for c in uniq:
            idx = np.where(labels == c)[0]
            if idx.size >= 2 * min_sub:
                cands.append((idx.size, c, idx))
        if not cands:
            return labels, cur_score, False
        cands.sort(reverse=True)

        best_labels = labels
        best_sc = cur_score
        did_split = False
        for _, c, idx in cands[:5]:
            m = idx.size
            subA = self.A[np.ix_(idx, idx)]
            flat_min = int(np.argmin(subA))
            u, v = divmod(flat_min, m)
            if u == v:
                continue
            part = (subA[:, v] > subA[:, u]).astype(int)
            part[u] = 0
            part[v] = 1
            n1 = int(np.sum(part == 1))
            n0 = m - n1
            if n0 < min_sub or n1 < min_sub:
                continue
            prop = labels.copy()
            prop[idx[part == 1]] = int(prop.max()) + 1
            n_c, W_c = self._compute_stats(canonical_labels(prop))
            sc = self._score_from_stats(n_c, W_c)
            if sc > best_sc + 1e-10:
                best_sc = sc
                best_labels = canonical_labels(prop)
                did_split = True
        return best_labels, best_sc, did_split

    def refine(self, labels: np.ndarray) -> np.ndarray:
        orig = np.asarray(labels, dtype=int).copy()
        clusters = [int(c) for c in np.unique(orig) if c != 0]
        if self.all_in_clusters and len(clusters) < 2:
            return orig
        if not clusters:
            return orig

        n_c0, W_c0 = self._compute_stats(canonical_labels(orig))
        orig_score = self._score_from_stats(n_c0, W_c0)

        lab, cur_score = self._single_gene_sweeps(orig, self.max_pass)
        for _ in range(3):
            lab, cur_score = self._merge_sweeps(lab, cur_score)
            lab_s, sc_s, did_split = self._try_2way_split(lab, cur_score)
            if did_split:
                lab, cur_score = self._single_gene_sweeps(lab_s, max(5, self.max_pass // 2))
            else:
                break

        if (not self.all_in_clusters) and self.min_module_size > 1:
            for _ in range(6):
                counts = np.bincount(lab)
                small = np.where(
                    (np.arange(counts.size) > 0) & (counts > 0) & (counts < self.min_module_size)
                )[0]
                if small.size == 0:
                    break
                cand = lab.copy()
                for s in small:
                    cand[cand == s] = 0
                if not np.any(cand > 0):
                    break
                cand, cur_score = self._single_gene_sweeps(cand, max(5, self.max_pass // 2))
                cand, cur_score = self._merge_sweeps(cand, cur_score)
                lab = cand

        # Guarantee strict non-degradation when no external min_module_size truncation applies.
        if self.min_module_size <= 1:
            n_cf, W_cf = self._compute_stats(lab)
            if self._score_from_stats(n_cf, W_cf) + 1e-12 < orig_score:
                return np.asarray(consolidate_labels(orig), dtype=int)

        return np.asarray(consolidate_labels(lab), dtype=int)


class MultiObjectiveCorrelationRefiner:
    """Pure-NumPy vectorized Gauss-Seidel scalarized local search for ``(cohesion, coverage)``.

    Maximizes ``s_cohesion * cohesion(labels) + s_coverage * coverage(labels)``
    while allowing elements to enter and leave the unassigned background class
    (label ``0``).  Uses block-first-mover vectorized screening so converged
    sweeps terminate in microseconds while remaining mathematically identical
    to sequential single-element Gauss-Seidel ascent.
    """

    def __init__(
        self,
        abscor: np.ndarray,
        metric_names: Sequence[str],
        g_max: int,
        all_in_clusters: bool,
        max_pass: int = 12,
        min_module_size: int = 1,
    ):
        A0 = np.abs(np.asarray(abscor, dtype=np.float64)).copy()
        np.fill_diagonal(A0, 0.0)
        self.A0 = A0
        self.n = A0.shape[0]
        self.g_max = int(g_max)
        self.all_in_clusters = bool(all_in_clusters)
        self.max_pass = int(max_pass)
        self.min_module_size = max(1, int(min_module_size))
        self.metric_names = list(metric_names)
        self.coh_first = (self.metric_names[0] == "cohesion")

    @staticmethod
    def supports(metric_names: Sequence[str], all_in_clusters: bool) -> bool:
        return (
            (not all_in_clusters)
            and len(metric_names) == 2
            and set(metric_names) == {"cohesion", "coverage"}
        )

    def refine(self, labels: np.ndarray, s_obj0: float, s_obj1: float,
               block_size: int = 64) -> np.ndarray:
        s1, s2 = (float(s_obj0), float(s_obj1)) if self.coh_first else (float(s_obj1), float(s_obj0))
        A0 = self.A0
        n = self.n
        labels = np.asarray(labels, dtype=np.int32)
        clusters = [int(c) for c in np.unique(labels) if c > 0]
        if not clusters:
            return np.asarray(labels, dtype=int).copy()
        K = len(clusters)
        lab = np.full(n, -1, dtype=np.int32)
        for j, c in enumerate(clusters):
            lab[labels == c] = j

        Z = np.zeros((n, K), dtype=np.float64)
        assigned = np.where(lab >= 0)[0]
        Z[assigned, lab[assigned]] = 1.0
        S = A0 @ Z
        sizes = Z.sum(axis=0).astype(np.int64)
        in_m = (Z * S).sum(axis=0)
        terms = np.where(sizes > 1, in_m / np.maximum(sizes - 1, 1), 0.0)

        total_coh = float(terms.sum())
        n_coh = int(sizes[sizes > 1].sum())
        inv_n = 1.0 / float(n)
        cur_score = (s1 * (total_coh / float(n_coh)) + s2 * (float(n_coh) * inv_n)) if n_coh >= 2 else -1e18

        def _eval_slice(i0: int, i1: int):
            m = i1 - i0
            a_sl = lab[i0:i1]
            S_sl = S[i0:i1]
            rows = np.arange(m)

            has_a = a_sl >= 0
            safe_a = np.where(has_a, a_sl, 0)
            na_old = np.where(has_a, sizes[safe_a], 0)
            na_new = np.where(has_a, na_old - 1, 0)
            Si_a = S_sl[rows, safe_a]
            ina_new = np.where(has_a, in_m[safe_a] - 2.0 * Si_a, 0.0)
            ta_new = np.where(na_new > 1, ina_new / np.maximum(na_new - 1, 1), 0.0)
            dcoh_a = np.where(has_a, ta_new - terms[safe_a], 0.0)
            dn_a = np.where(has_a, np.where(na_old > 2, -1, np.where(na_old == 2, -2, 0)), 0)

            nc0 = n_coh + dn_a
            tcoh0 = total_coh + dcoh_a
            valid0 = has_a & (nc0 >= 2)
            sc0 = np.where(valid0, s1 * (tcoh0 / np.maximum(nc0, 1)) + s2 * (nc0 * inv_n), -1e18)

            active_b = sizes > 0
            nb_old = sizes[None, :]
            nb_new = nb_old + 1
            inb_new = in_m[None, :] + 2.0 * S_sl
            tb_new = np.where(nb_new > 1, inb_new / np.maximum(nb_new - 1, 1), 0.0)
            dcoh_b = tb_new - terms[None, :]
            dn_b = np.where(nb_old >= 2, 1, np.where(nb_old == 1, 2, 0))
            nc_c = n_coh + dn_a[:, None] + dn_b
            tcoh_c = total_coh + dcoh_a[:, None] + dcoh_b

            valid_b = active_b[None, :] & (nc_c >= 2)
            if np.any(has_a):
                valid_b[rows[has_a], a_sl[has_a]] = False
            sc_b = np.where(valid_b, s1 * (tcoh_c / np.maximum(nc_c, 1)) + s2 * (nc_c * inv_n), -1e18)

            best_b_cl = np.argmax(sc_b, axis=1)
            best_sc_cl = sc_b[rows, best_b_cl]

            use_cl = best_sc_cl > sc0
            best_sc = np.where(use_cl, best_sc_cl, sc0)
            best_b = np.where(use_cl, best_b_cl, -1)
            return best_sc, best_b

        for _ in range(self.max_pass):
            sc_all, b_all = _eval_slice(0, n)
            imp_idx = np.where(sc_all > cur_score + 1e-10)[0]
            if imp_idx.size == 0:
                break

            improved = False
            pos = int(imp_idx[0])
            first_ready = True
            while pos < n:
                if first_ready:
                    offset = 0
                    best_b = int(b_all[pos])
                    best_sc = float(sc_all[pos])
                    first_ready = False
                else:
                    end = min(pos + block_size, n)
                    sc_blk, b_blk = _eval_slice(pos, end)
                    imp_blk = np.where(sc_blk > cur_score + 1e-10)[0]
                    if imp_blk.size == 0:
                        pos = end
                        continue
                    offset = int(imp_blk[0])
                    best_b = int(b_blk[offset])
                    best_sc = float(sc_blk[offset])

                i = pos + offset
                a = int(lab[i])
                Ai_col = A0[:, i]
                if a >= 0:
                    na_old = int(sizes[a])
                    na_new = na_old - 1
                    ina_new = float(in_m[a]) - 2.0 * float(S[i, a])
                    ta_new = (ina_new / float(na_new - 1)) if na_new > 1 else 0.0
                    total_coh += ta_new - float(terms[a])
                    if na_old > 2:
                        n_coh -= 1
                    elif na_old == 2:
                        n_coh -= 2
                    sizes[a] = na_new
                    in_m[a] = ina_new
                    terms[a] = ta_new
                    S[:, a] -= Ai_col

                if best_b >= 0:
                    nb_old = int(sizes[best_b])
                    nb_new = nb_old + 1
                    inb_new = float(in_m[best_b]) + 2.0 * float(S[i, best_b])
                    tb_new = inb_new / float(nb_new - 1)
                    total_coh += tb_new - float(terms[best_b])
                    if nb_old >= 2:
                        n_coh += 1
                    elif nb_old == 1:
                        n_coh += 2
                    sizes[best_b] = nb_new
                    in_m[best_b] = inb_new
                    terms[best_b] = tb_new
                    S[:, best_b] += Ai_col

                lab[i] = best_b
                cur_score = best_sc
                improved = True
                pos = i + 1

            if not improved:
                break

        out = np.where(lab >= 0, lab + 1, 0).astype(int)
        out = canonical_labels(out, drop_singletons=True)
        if self.min_module_size > 2:
            uniq, cnts = np.unique(out, return_counts=True)
            cand = out.copy()
            for u, c in zip(uniq, cnts):
                if u > 0 and c < self.min_module_size:
                    cand[cand == u] = 0
            if np.any(cand > 0):
                out = canonical_labels(cand, drop_singletons=True)
        return np.asarray(consolidate_labels(out), dtype=int)


class FactorRefiner:
    """Greedy reassignment refinement for the ``loglik_factor`` family."""

    def __init__(
        self,
        cor: np.ndarray,
        metric_name: str,
        n_samples: int,
        g_max: int,
        all_in_clusters: bool,
        max_pass: int = 10,
        max_elements: int = 1500,
        n_candidates: int = 3,
    ):
        self.R = np.asarray(cor, dtype=float)
        self.absR = np.abs(self.R)
        self.n_candidates = max(int(n_candidates), 1)
        self.n = self.R.shape[0]
        self.q = factor_rank(metric_name)
        self.d = int(n_samples)
        self.g_max = g_max
        self.all_in_clusters = all_in_clusters
        self.max_pass = max_pass
        self.max_elements = max_elements

        base = metric_name.partition("@")[0]
        if base == "loglik_factor":
            self.half_penalty = 0.0
        elif base == "loglik_factor_bic":
            self.half_penalty = 0.5 * float(_log(max(self.d, 2)))
        elif base == "loglik_factor_aic":
            self.half_penalty = 1.0
        else:
            raise ValueError(f"factor local search not defined for {metric_name!r}")

    @staticmethod
    def supports(metric_names) -> bool:
        return all(m.partition("@")[0] in FACTOR_METRICS for m in metric_names)

    def _term(self, idx: np.ndarray) -> float:
        if idx.size <= 1:
            return 0.0
        return _factor_block_term(self.R[np.ix_(idx, idx)], self.q, self.d)

    def _params(self, n_m: int) -> int:
        if n_m <= 1:
            return 0
        qe = min(self.q, n_m - 1)
        if qe < 1:
            return 0
        return n_m * qe - qe * (qe - 1) // 2 + 1

    def _affinity(self, labels, cluster_ids):
        ind = np.zeros((self.n, len(cluster_ids)))
        for j, c in enumerate(cluster_ids):
            ind[labels == c, j] = 1.0
        counts = np.maximum(ind.sum(axis=0), 1.0)
        return (self.absR @ ind) / counts

    def refine(self, labels: np.ndarray) -> np.ndarray:
        labels = np.asarray(labels, dtype=int).copy()
        if self.n > self.max_elements:
            return labels
        clusters = [int(c) for c in np.unique(labels) if c != 0]
        if len(clusters) < 2:
            return labels

        members = {c: np.where(labels == c)[0] for c in clusters}
        term = {c: self._term(members[c]) for c in clusters}

        for _ in range(self.max_pass):
            improved = False
            live = [c for c in members if members[c].size > 0]
            if len(live) < 2:
                break
            aff = self._affinity(labels, live)
            order = np.argsort(-aff, axis=1)[:, : self.n_candidates]

            for i in range(self.n):
                a = int(labels[i])
                if a == 0:
                    continue
                idx_a_new = members[a][members[a] != i]
                if idx_a_new.size == 0 and sum(1 for c in members if members[c].size > 0) <= 2:
                    continue
                term_a_new = self._term(idx_a_new)
                d_params_a = self._params(idx_a_new.size) - self._params(members[a].size)

                best_gain, best_b, best_pack = 1e-9, None, None
                for j in order[i]:
                    b = live[j]
                    if b == a or members[b].size == 0:
                        continue
                    idx_b_new = np.append(members[b], i)
                    term_b_new = self._term(idx_b_new)
                    d_params = d_params_a + (self._params(idx_b_new.size) - self._params(members[b].size))
                    gain = (
                        (term_a_new - term[a])
                        + (term_b_new - term[b])
                        - self.half_penalty * d_params
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_b = b
                        best_pack = (idx_a_new, term_a_new, idx_b_new, term_b_new)

                if best_b is not None:
                    idx_a_new, term_a_new, idx_b_new, term_b_new = best_pack
                    labels[i] = best_b
                    members[a], term[a] = idx_a_new, term_a_new
                    members[best_b], term[best_b] = idx_b_new, term_b_new
                    improved = True
            if not improved:
                break

        return np.asarray(consolidate_labels(labels), dtype=int)
