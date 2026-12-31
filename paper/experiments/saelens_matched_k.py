"""Is the real-data result a consequence of how many modules each method returns?

In ``saelens_benchmark.py`` every method chooses its own module count.  The
penalized criterion settles at or near the permitted maximum of 20 modules,
whereas Leiden and WGCNA at their default settings return between 5 and 17.  The
benchmark's F1 depends on the number of predicted modules, so that comparison
mixes two things: where a method draws the boundaries, and how many it draws.

This script separates them on the same six compendia, gene sets and curated
modules:

1. **Fixed module count.**  GCM (``loglik``), Leiden (resolution bisected),
   spectral, and average- and complete-linkage clustering are each asked for the
   same K, for K in ``K_GRID``.
2. **Tuned WGCNA.**  WGCNA does not accept a module count, so it is given the
   best configuration of its (power x minimum module size) grid *scored against
   the curated modules*, an advantage no real user has.
3. **Chance level.**  Each GCM partition is compared with random partitions
   that have the same module sizes (gene labels permuted), which gives the F1
   that module sizes alone would produce.

The recommended ``loglik_aic`` fit is repeated as a check that this script and
``saelens_benchmark.py`` see the same data: its F1 must equal the stored one.

Outputs (../results):
  saelens_matched_k.json          every score
  saelens_matched_k_table.tex     mean F1 by method and K
  saelens_matched_k_macros.tex    scalar macros for the manuscript

Run from the repo root (about 40 minutes on six cores):

    PYTHONPATH=. python3 paper/experiments/saelens_matched_k.py
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one process per dataset instead

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import binomtest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as B  # noqa: E402
import saelens_benchmark as S  # noqa: E402
from gcmrk import cluster  # noqa: E402
from gcmrk.data import normalize_data, pearson_correlation  # noqa: E402

RESULTS = S.RESULTS
K_GRID = (5, 10, 15, 20, 30)
N_PERM = 200
N_PERM_P = 2000            # draws for the permutation p-value
FIXED = ["gcm", "leiden", "spectral", "hier_avg", "hier_comp"]
LABELS = {"gcm": "\\tool{} (\\texttt{loglik})", "leiden": "Leiden",
          "spectral": "spectral", "hier_avg": "hierarchical (average)",
          "hier_comp": "hierarchical (complete)"}


def f1_of(labels, genes, sources) -> float:
    """Mean F1 over a dataset's curated sources, as in saelens_benchmark.py."""
    pred = S.labels_to_modules(np.asarray(labels), genes)
    return float(np.mean([S.score_modules(known, pred, genes)["f1rr"]
                          for known in sources.values()]))


def chance(labels, genes, sources, seed) -> dict:
    """F1 of partitions with the same module sizes and random membership."""
    rng = np.random.default_rng(seed)
    v = np.array([f1_of(rng.permutation(labels), genes, sources)
                  for _ in range(N_PERM)])
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "q95": float(np.quantile(v, 0.95)), "max": float(v.max())}


def chance_p(name: str) -> tuple[str, dict]:
    """Permutation p-value of the free-running loglik_aic partition.

    Refits it, checks the score and the first N_PERM draws against the saved
    ones, and extends the same random stream to N_PERM_P draws.
    """
    X, genes, sources = S.load_dataset(name, 500, 5, 0.25)
    lab = np.asarray(cluster(X, targets=["loglik_aic"], g_max=S.G_MAX, **S.GA).labels)
    f, rng = f1_of(lab, genes, sources), np.random.default_rng(1)
    v = np.array([f1_of(rng.permutation(lab), genes, sources)
                  for _ in range(N_PERM_P)])
    return name, {"f1": f, "first_mean": float(v[:N_PERM].mean()),
                  "n": N_PERM_P, "p": float((1 + (v >= f).sum()) / (1 + N_PERM_P))}


def add_chance_p(path, workers) -> None:
    data = json.loads(path.read_text())
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, r in ex.map(chance_p, list(data["results"])):
            old = data["results"][name]["loglik_aic"]
            assert np.isclose(r["f1"], old["f1"], atol=1e-12), name
            assert np.isclose(r["first_mean"], old["chance"]["mean"], atol=1e-12), name
            old["chance"] |= {"p": r["p"], "p_draws": r["n"]}
            print(f"{name}: F1={r['f1']:.4f} permutation p={r['p']:.4f}", flush=True)
    path.write_text(json.dumps(data, indent=1))


def n_mod(labels) -> int:
    lab = np.unique(labels)
    return int((lab != 0).sum())


def run_dataset(name: str) -> tuple[str, dict]:
    t0 = time.time()
    X, genes, sources = S.load_dataset(name, 500, 5, 0.25)
    Xn = normalize_data(X, by_sample=True)
    cor = pearson_correlation(Xn, rowvar=True)
    cond = squareform(B.abscor_distance(cor), checks=False)
    Z = {m: linkage(cond, method=m) for m in ("average", "complete")}
    out = {"fixed_k": {}}

    aic = np.asarray(cluster(X, targets=["loglik_aic"], g_max=S.G_MAX,
                             **S.GA).labels)
    f = f1_of(aic, genes, sources)
    c = chance(aic, genes, sources, seed=1)
    out["loglik_aic"] = {"k": n_mod(aic), "f1": f, "chance": c}
    print(f"[{name}] loglik_aic k={n_mod(aic)} F1={f:.3f} "
          f"chance={c['mean']:.3f} ({time.time()-t0:.0f}s)", flush=True)

    for k in K_GRID:
        lab = {"gcm": np.asarray(cluster(X, targets=["loglik"], g_max=k,
                                         **S.GA).labels)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lab["leiden"] = np.asarray(B.leiden(cor, Xn, k, np.random.default_rng(0)))
            lab["spectral"] = np.asarray(B.spectral(cor, Xn, k, np.random.default_rng(0)))
        lab["hier_avg"] = fcluster(Z["average"], t=k, criterion="maxclust")
        lab["hier_comp"] = fcluster(Z["complete"], t=k, criterion="maxclust")
        out["fixed_k"][str(k)] = {
            m: {"k": n_mod(v), "f1": f1_of(v, genes, sources)}
            for m, v in lab.items()}
        out["fixed_k"][str(k)]["chance_gcm_sizes"] = chance(
            lab["gcm"], genes, sources, seed=k)
        print(f"[{name}] K={k}: " + "  ".join(
            f"{m}={r['f1']:.3f}(k={r['k']})"
            for m, r in out["fixed_k"][str(k)].items() if "f1" in r)
            + f" ({time.time()-t0:.0f}s)", flush=True)

    entry = B.wgcna_batch([X])[0]
    runs = [{"power": r["power"], "min_module_size": r["min_module_size"],
             "k": n_mod(r["labels"]), "f1": f1_of(r["labels"], genes, sources)}
            for r in entry["runs"]]
    out["wgcna_default"] = {
        "k": n_mod(B.wgcna_default(entry)),
        "f1": f1_of(B.wgcna_default(entry), genes, sources)}
    out["wgcna_grid"] = runs
    out["wgcna_oracle"] = max(runs, key=lambda r: r["f1"])
    print(f"[{name}] WGCNA default {out['wgcna_default']} "
          f"oracle {out['wgcna_oracle']}", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    return name, out


def write_latex(data) -> None:
    res = data["results"]
    names = list(res)

    def mean_f1(m, k):
        return float(np.mean([res[n]["fixed_k"][str(k)][m]["f1"] for n in names]))

    def mean_chance(k):
        return float(np.mean([res[n]["fixed_k"][str(k)]["chance_gcm_sizes"]["mean"]
                              for n in names]))

    rows = ["\\begin{tabular}{@{}l" + "r" * len(K_GRID) + "@{}}", "\\hline",
            "Method & " + " & ".join(f"$K={k}$" for k in K_GRID) + " \\\\",
            "\\hline"]
    for m in FIXED:
        rows.append(f"{LABELS[m]} & " + " & ".join(
            f"{mean_f1(m, k):.3f}" for k in K_GRID) + " \\\\")
    rows.append("random modules of \\tool{}'s sizes & " + " & ".join(
        f"{mean_chance(k):.3f}" for k in K_GRID) + " \\\\")
    rows += ["\\hline", "\\end{tabular}"]
    (RESULTS / "saelens_matched_k_table.tex").write_text("\n".join(rows) + "\n")

    M = ""

    def mac(n, v):
        return f"\\newcommand{{\\{n}}}{{{v}}}\n"

    aic = np.array([res[n]["loglik_aic"]["f1"] for n in names])
    M += mac("MatchAtBound",
             sum(res[n]["loglik_aic"]["k"] == S.G_MAX for n in names))
    M += mac("MatchGMax", S.G_MAX)
    # fixed K = 20, the count the recommended criterion settles near
    gcm = np.array([res[n]["fixed_k"]["20"]["gcm"]["f1"] for n in names])
    M += mac("MatchGcmScore", f"{gcm.mean():.3f}")
    for m, s in [("leiden", "Leiden"), ("spectral", "Spectral"),
                 ("hier_avg", "Hier"), ("hier_comp", "HierComp")]:
        o = np.array([res[n]["fixed_k"]["20"][m]["f1"] for n in names])
        pos = int((gcm > o).sum())
        M += mac(f"Match{s}Score", f"{o.mean():.3f}")
        M += mac(f"Match{s}Beaten", f"{pos}/{len(names)}")
        M += mac(f"Match{s}P", f"{binomtest(pos, len(names), 0.5).pvalue:.3f}")
        # ... and over every dataset x K combination, as a description only
        tot = sum(res[n]["fixed_k"][str(k)]["gcm"]["f1"]
                  > res[n]["fixed_k"][str(k)][m]["f1"]
                  for n in names for k in K_GRID)
        M += mac(f"Match{s}AllK", f"{tot}/{len(names) * len(K_GRID)}")
    ora = np.array([res[n]["wgcna_oracle"]["f1"] for n in names])
    pos = int((aic > ora).sum())
    M += mac("MatchWgcnaOraScore", f"{ora.mean():.3f}")
    M += mac("MatchWgcnaOraBeaten", f"{pos}/{len(names)}")
    M += mac("MatchWgcnaOraAhead", f"{int((ora > aic).sum())}/{len(names)}")
    M += mac("MatchWgcnaSettings", len({(w["power"], w["min_module_size"])
                                        for w in res[names[0]]["wgcna_grid"]}))
    M += mac("MatchWgcnaOraP", f"{binomtest(pos, len(names), 0.5).pvalue:.3f}")
    ch = np.array([res[n]["loglik_aic"]["chance"]["mean"] for n in names])
    above = sum(res[n]["loglik_aic"]["f1"] > res[n]["loglik_aic"]["chance"]["max"]
                for n in names)
    M += mac("MatchChanceScore", f"{ch.mean():.3f}")
    M += mac("MatchAboveChance", f"{above}/{len(names)}")
    M += mac("MatchNPerm", N_PERM)
    # where the lead starts: wins over Leiden, and over complete linkage, by K
    words = {5: "Five", 10: "Ten", 15: "Fifteen", 20: "Twenty", 30: "Thirty"}
    for k in K_GRID:
        for m, short in (("leiden", "Leiden"), ("hier_comp", "HierComp")):
            w = sum(res[n]["fixed_k"][str(k)]["gcm"]["f1"]
                    > res[n]["fixed_k"][str(k)][m]["f1"] for n in names)
            M += mac(f"Match{short}Wins{words[k]}", w)
        M += mac(f"MatchLeidenDiff{words[k]}",
                 f"{mean_f1('gcm', k) - mean_f1('leiden', k):+.3f}")
    # the text says "all of them" for these counts and "in both human compendia"
    assert all(res[n]["fixed_k"][str(k)]["gcm"]["f1"]
               > res[n]["fixed_k"][str(k)]["leiden"]["f1"]
               for n in names for k in K_GRID if k >= 10)
    assert [n for n in names if res[n]["loglik_aic"]["f1"]
            <= res[n]["loglik_aic"]["chance"]["max"]] == ["human_tcga", "human_gtex"]
    ten = [(r["fixed_k"]["10"]["gcm"]["f1"], r["fixed_k"]["10"]["hier_comp"]["f1"])
           for r in res.values()]
    assert sum(a > b for a, b in ten) == sum(a < b for a, b in ten) == 3
    ks = [res[n]["loglik_aic"]["k"] for n in names]
    M += mac("MatchAicKMin", min(ks)) + mac("MatchAicKMax", max(ks))
    dk = [res[n]["wgcna_default"]["k"] for n in names]
    M += mac("MatchWgcnaDefKMin", min(dk)) + mac("MatchWgcnaDefKMax", max(dk))
    for n, short in (("human_tcga", "Tcga"), ("human_gtex", "Gtex")):
        M += mac(f"Match{short}Score", f"{res[n]['loglik_aic']['f1']:.3f}")
        M += mac(f"Match{short}Chance", f"{res[n]['loglik_aic']['chance']['mean']:.3f}")
        M += mac(f"Match{short}ChanceMax", f"{res[n]['loglik_aic']['chance']['max']:.3f}")
        M += mac(f"Match{short}Wgcna", f"{res[n]['wgcna_oracle']['f1']:.3f}")
        if "p" in res[n]["loglik_aic"]["chance"]:
            M += mac(f"Match{short}P", f"{res[n]['loglik_aic']['chance']['p']:.3f}")
    if all("p" in res[n]["loglik_aic"]["chance"] for n in names):
        other = [res[n]["loglik_aic"]["chance"] for n in names if "human" not in n]
        M += mac("MatchPDraws", other[0]["p_draws"])
        M += mac("MatchOtherPMax", f"{max(c['p'] for c in other):.4f}")
    # GCM at whichever K suits it best, against WGCNA tuned the same way
    top = np.array([max(res[n]["fixed_k"][str(k)]["gcm"]["f1"] for k in K_GRID)
                    for n in names])
    M += mac("MatchGcmBestKScore", f"{top.mean():.3f}")
    M += mac("MatchWgcnaOraOverBestK", f"{int((ora > top).sum())}/{len(names)}")
    (RESULTS / "saelens_matched_k_macros.tex").write_text(M)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--from-json", action="store_true",
                    help="rewrite the table and macros without refitting")
    ap.add_argument("--chance-p", action="store_true",
                    help="add permutation p-values to a finished run (minutes)")
    args = ap.parse_args()
    path = RESULTS / "saelens_matched_k.json"
    if args.chance_p:
        add_chance_p(path, args.workers)
        write_latex(json.loads(path.read_text()))
        return
    if args.from_json:
        write_latex(json.loads(path.read_text()))
        return

    stored = json.loads((RESULTS / "saelens.json").read_text())["results"]
    names = list(stored)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = dict(ex.map(run_dataset, names))
    for n in names:                          # same data, same fit as published
        a, b = res[n]["loglik_aic"]["f1"], stored[n]["methods"]["gcm_loglik"]["f1rr"]
        res[n]["reproduces_saelens_json"] = bool(abs(a - b) < 1e-9)
        if not res[n]["reproduces_saelens_json"]:
            print(f"WARNING {n}: loglik_aic F1 {a:.6f} here, {b:.6f} stored")
    data = {"meta": {"k_grid": list(K_GRID), "n_perm": N_PERM, "ga": S.GA,
                     "g_max": S.G_MAX, "wgcna_powers": list(B.WGCNA_POWERS),
                     "wgcna_min_sizes": list(B.WGCNA_MIN_SIZES),
                     "seconds": round(time.time() - t0, 1)},
            "results": {n: res[n] for n in names}}
    path.write_text(json.dumps(data, indent=1))
    write_latex(data)
    print(f"Done in {time.time()-t0:.0f}s -> {path}")


if __name__ == "__main__":
    main()
