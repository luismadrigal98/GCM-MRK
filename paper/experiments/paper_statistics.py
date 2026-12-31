"""Every paired test quoted in the manuscript text, from the stored scores.

The benchmark scripts save one score per dataset and method.  This script runs
the tests on those files and writes the numbers as LaTeX macros, so that no
difference or p-value in the manuscript is typed by hand.

All tests are two-sided Wilcoxon signed-rank tests on scores paired by dataset.
Holm's correction is applied within each family of comparisons.

Outputs (../results): paper_statistics.json, paper_statistics_macros.tex

Run from the repo root (seconds):
    python3 paper/experiments/paper_statistics.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parent.parent / "results"


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def paired(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    p = 1.0 if np.allclose(a, b) else float(wilcoxon(a, b).pvalue)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "diff": float((a - b).mean()), "p": p, "n": len(a)}


def holm(tests: dict) -> None:
    """Add Holm-adjusted p-values in place."""
    order = sorted(tests, key=lambda k: tests[k]["p"])
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * tests[k]["p"]))
        tests[k]["p_holm"] = running


def fmt(p: float) -> str:
    """Exact down to 0.001, as PLOS asks; then a bound."""
    if p < 0.0001:
        return "<0.0001"
    if p < 0.001:
        return "<0.001"
    return f"={p:.3f}" if p < 0.1 else f"={p:.2f}"


def main() -> None:
    out, M = {}, ""

    def mac(name, val):
        nonlocal M
        M += f"\\newcommand{{\\{name}}}{{{val}}}\n"

    base, miss = load("baselines"), load("misspecification_n15")

    # --- noise sweep: each GCM variant against every competitor ----------- #
    sweep = base["noise_sweep"]
    rivals = [m for m in sweep if m not in ("memetic", "factor_auto", "no_local")]
    for nl in ("1.5", "2.0"):
        for lead in ("memetic", "factor_auto"):
            t = {m: paired(sweep[lead][nl], sweep[m][nl]) for m in rivals}
            holm(t)
            out[f"sweep_{nl}_{lead}"] = t
        out[f"ablation_{nl}"] = paired(sweep["memetic"][nl], sweep["no_local"][nl])
        out[f"factor_vs_memetic_{nl}"] = paired(sweep["factor_auto"][nl],
                                                sweep["memetic"][nl])
    hard, ext = out["sweep_1.5_memetic"], out["sweep_2.0_memetic"]
    mac("StatHardMaxHolm", fmt(max(v["p_holm"] for v in hard.values())))
    mac("StatHardWgcnaDiff", f"{hard['wgcna_oracle']['diff']:.2f}")
    mac("StatHardWgcnaP", fmt(hard["wgcna_oracle"]["p"]))
    mac("StatHardHierDiff", f"{hard['hier_avg']['diff']:.2f}")
    mac("StatHardFactorP", fmt(out["factor_vs_memetic_1.5"]["p"]))
    mac("StatExtWgcnaDiff", f"{ext['wgcna_oracle']['diff']:.2f}")
    mac("StatExtWgcnaP", fmt(ext["wgcna_oracle"]["p"]))
    fx = out["sweep_2.0_factor_auto"]["wgcna_oracle"]
    mac("StatExtFactorWgcnaDiff", f"{fx['diff']:.2f}")
    mac("StatExtFactorWgcnaP", fmt(fx["p"]))
    mac("StatAblHardDiff", f"{out['ablation_1.5']['diff']:.3f}")
    mac("StatAblHardP", fmt(out["ablation_1.5"]["p"]))
    mac("StatAblExtP", fmt(out["ablation_2.0"]["p"]))

    # --- module count unknown --------------------------------------------- #
    sel = base["model_selection"]
    dev = {m: np.abs(np.asarray(v["k"], float) - 5) for m, v in sel.items()}
    out["select_k_dev"] = paired(dev["memetic_aic"], dev["leiden_free"])
    out["select_ari"] = paired(sel["memetic_aic"]["ari"], sel["leiden_free"]["ari"])
    mac("StatSelDevGcm", f"{dev['memetic_aic'].mean():.2f}")
    mac("StatSelDevLeiden", f"{dev['leiden_free'].mean():.2f}")
    mac("StatSelDevP", fmt(out["select_k_dev"]["p"]))
    mac("StatSelAriP", fmt(out["select_ari"]["p"]))

    # --- unstructured genes ------------------------------------------------ #
    ng = base["noise_genes"]
    t = {m: paired(ng["memetic"], v) for m, v in ng.items() if m != "memetic"}
    holm(t)
    out["noise_genes"] = t
    mac("NoiseGeneHierCompARI", f"{np.mean(ng['hier_comp']):.2f}")
    mac("StatNoiseGeneMaxHolm", fmt(max(v["p_holm"] for v in t.values())))
    mac("StatNoiseGeneOraDiff", f"{t['wgcna_oracle']['diff']:.2f}")
    mac("StatNoiseGeneOraP", fmt(t["wgcna_oracle"]["p_holm"]))

    # --- runtime statements ------------------------------------------------- #
    sc = json.loads((RESULTS / "scaling.json").read_text())["results"]
    mac("ScaleMinARI", f"{np.floor(1000 * min(v['ari'] for v in sc['memetic'].values())) / 1000:.3f}")
    big = max(sc["memetic"], key=int)
    ratio = [sc["memetic"][big]["seconds"] / sc[m][big]["seconds"]
             for m in ("leiden", "wgcna_default")]
    assert all(2 <= r <= 3 for r in ratio), "text says two to three times slower"

    # --- processes that violate the model ---------------------------------- #
    short = {"onefactor": "OneFac", "multifactor": "MultiFac", "hub": "Hub",
             "overlapping": "Overlap", "counts": "Counts", "network": "Network"}
    con, fac = {}, {}
    for g, r in miss["results"].items():
        ari = r["ari"]
        riv = {m: np.mean(v) for m, v in ari.items()
               if m not in ("memetic", "factor_auto")}
        best = max(riv, key=riv.get)
        con[g] = paired(ari["memetic"], ari[best]) | {"best": best}
        fac[g] = paired(ari["factor_auto"], ari[best]) | {"best": best}
    holm(con)
    holm(fac)
    out["misspec_constrained"], out["misspec_factor"] = con, fac
    for g, s in short.items():
        mac(f"StatMis{s}P", fmt(con[g]["p"]))
        mac(f"StatMis{s}FactorP", fmt(fac[g]["p"]))

    (RESULTS / "paper_statistics.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "paper_statistics_macros.tex").write_text(M)
    print(M)
    for fam in ("misspec_constrained", "misspec_factor"):
        print(fam, {g: (v["best"], round(v["diff"], 3), round(v["p"], 4),
                        round(v["p_holm"], 4)) for g, v in out[fam].items()})


if __name__ == "__main__":
    main()
