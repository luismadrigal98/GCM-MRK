"""Does more data repair the failures, as it would under a correct model?

A maximum-likelihood partition can outscore the planted one in any finite sample,
even when the model is right, so "the optimum beats the truth" rules out a failed
search but does not by itself show that the model is wrong.  What separates the two
is the sample size: under a correct model recovery approaches 1 as samples
accumulate, and under a wrong one the optimum stays in the wrong place.

This script fits the constrained objective to the one-factor design (correct model)
and to the two processes on which it fails (multi-factor, hub), at the noise level
of the main misspecification table, for increasing numbers of samples.

Outputs (../results): misspecification_samples.json, *_table.tex, *_macros.tex

Run from the repo root (about two minutes on six cores):

    PYTHONPATH=. python3 paper/experiments/misspecification_samples.py
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score as ARI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import misspecification as MS  # noqa: E402
from gcmrk import cluster  # noqa: E402
from gcmrk import metrics as M  # noqa: E402
from gcmrk.data import normalize_data, pearson_correlation  # noqa: E402

RESULTS = MS.RESULTS
NOISE = 1.5
SAMPLES = (50, 200, 1000)
SEEDS = 10
PROCESSES = {"onefactor": "one-factor (correct model)",
             "multifactor": "multi-factor", "hub": "hub-and-spoke"}


def fit(task):
    gen, d, seed = task
    MS.N_SAMPLES = d                    # the generators read this at call time
    X, t = MS.GENERATORS[gen](MS.MODULES, NOISE, seed)
    assert X.shape[1] == d
    cor = pearson_correlation(normalize_data(X, by_sample=True), rowvar=True)
    lab = cluster(X, targets=["loglik"], g_max=len(np.unique(t)), **MS.GA).labels
    return {"process": gen, "samples": d, "seed": seed, "ari": float(ARI(t, lab)),
            "ll_gcm": float(M.log_likelihood_correlation(cor, lab)),
            "ll_truth": float(M.log_likelihood_correlation(cor, t))}


def main() -> None:
    if "--from-json" in sys.argv:           # rewrite the table and macros only
        write_latex(json.loads(
            (RESULTS / "misspecification_samples.json").read_text())["rows"])
        return
    t0 = time.time()
    tasks = [(g, d, s) for g in PROCESSES for d in SAMPLES for s in range(SEEDS)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(fit, tasks))
    (RESULTS / "misspecification_samples.json").write_text(json.dumps(
        {"meta": {"noise": NOISE, "samples": SAMPLES, "seeds": SEEDS, "ga": MS.GA},
         "rows": rows}, indent=1))
    write_latex(rows)
    print(f"done in {time.time() - t0:.0f}s")


def write_latex(rows) -> None:
    def cell(g, d):
        r = [x for x in rows if x["process"] == g and x["samples"] == d]
        a = np.array([x["ari"] for x in r])
        over = sum(x["ll_gcm"] > x["ll_truth"] + 1e-9 for x in r)
        return a.mean(), a.std(), over, len(r)

    tab = ["\\begin{tabular}{@{}l" + "r" * len(SAMPLES) + "@{}}", "\\hline",
           "Process & " + " & ".join(f"{d} samples" for d in SAMPLES) + " \\\\",
           "\\hline"]
    words = {50: "Few", 200: "Mid", 1000: "Many"}
    short = {"onefactor": "OneFac", "multifactor": "Multi", "hub": "Hub"}
    below = sum(x["ll_gcm"] < x["ll_truth"] - 1e-9 for x in rows)
    assert below == 0, "the search scored below the truth; the text says it never did"
    mac = (f"\\newcommand{{\\MoreSeeds}}{{{SEEDS}}}\n"
           f"\\newcommand{{\\MoreFits}}{{{len(rows)}}}\n")
    for g, name in PROCESSES.items():
        tab.append(name + " & " + " & ".join(
            "{:.2f}$\\pm${:.2f}".format(*cell(g, d)[:2]) for d in SAMPLES) + " \\\\")
        for d in SAMPLES:
            m, _, over, n = cell(g, d)
            mac += f"\\newcommand{{\\More{short[g]}{words[d]}ARI}}{{{m:.2f}}}\n"
            mac += f"\\newcommand{{\\More{short[g]}{words[d]}Over}}{{{over}/{n}}}\n"
            print(f"{g:12s} d={d:5d} ARI {m:.3f} outscores truth {over}/{n}")
    tab += ["\\hline", "\\end{tabular}"]
    (RESULTS / "misspecification_samples_table.tex").write_text("\n".join(tab) + "\n")
    (RESULTS / "misspecification_samples_macros.tex").write_text(mac)


if __name__ == "__main__":
    main()
