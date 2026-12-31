"""Collect the values behind every figure and table into results/S1_Data.zip.

PLOS asks for the numbers used to build graphs.  They already exist in the saved
results; this script rewrites them as plain CSV files named after the figure or
table they support, with figure and table numbers read from the manuscript body
so that the names cannot drift from the numbering.

Run from the repo root, after every analysis (seconds):

    python3 paper/experiments/export_s1_data.py
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
RESULTS = PAPER / "results"


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def table(header, rows) -> str:
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(header)
    wr.writerows(rows)
    return buf.getvalue()


def numbering() -> dict:
    """{'fig:saelens': 'Fig 5', 'tab:saelens': 'Table 5', ...} from the body."""
    body = (PAPER / "gcmrk_body.tex").read_text()
    out = {}
    for kind, word in (("fig", "Fig"), ("tab", "Table")):
        labels = re.findall(r"\\label\{(%s:\w+)\}" % kind, body)
        out |= {lab: f"{word} {i}" for i, lab in enumerate(labels, 1)}
    return out


def main() -> None:
    num = numbering()
    files: dict[str, tuple[str, str]] = {}      # name -> (text, what it supports)

    def add(name, labels, note, header, rows):
        where = ", ".join(num[x] for x in labels) if labels else "text"
        files[name] = (table(header, rows), f"{where}. {note}")

    def copy(name, labels, note, path):
        where = ", ".join(num[x] for x in labels) if labels else "text"
        files[name] = (Path(path).read_text(), f"{where}. {note}")

    fv = RESULTS / "figure_values"
    base, miss = load("baselines"), load("misspecification_n15")

    summary = load("benchmark")["rows"]       # without wall-clock times
    cols = [c for c in summary[0] if c != "runtime_s"]
    add("single_dataset_summary.csv", ["tab:benchmark"],
        "Clusters recovered, ARI and accuracy on the single-dataset designs, Iris "
        "and GSE183947.", cols, [[r[c] for c in cols] for r in summary])
    copy("convergence.csv", ["fig:convergence"],
         "Best and mean fitness by generation.", fv / "convergence.csv")
    add("noise_sweep.csv", ["tab:baselines", "fig:perfnoise", "fig:ablation"],
        "ARI of every method on every dataset; 'no_local' is the ablation.",
        ["method", "sigma", "dataset", "ari"],
        [[m, s, i, v] for m, d in base["noise_sweep"].items()
         for s, vals in d.items() for i, v in enumerate(vals)])
    add("misspecification.csv", ["tab:misspec", "fig:misspec"],
        "ARI by data-generating process, method and dataset, with the correlation "
        "contrast of each dataset.",
        ["process", "method", "dataset", "ari", "contrast"],
        [[g, m, i, v, r["contrast"][i]] for g, r in miss["results"].items()
         for m, vals in r["ari"].items() for i, v in enumerate(vals)])

    more = load("misspecification_samples")["rows"]
    add("samples_sweep.csv", ["tab:moresamples"],
        "ARI of the constrained objective by number of samples, with its value at "
        "the returned and at the planted partition.",
        list(more[0]), [list(r.values()) for r in more])

    sae, mat = load("saelens")["results"], load("saelens_matched_k")["results"]
    add("curated_modules.csv", ["tab:saelens", "fig:saelens"],
        "Recovery, relevance and F1 with every method choosing its own module "
        "count.",
        ["dataset", "samples", "method", "modules", "recovery", "relevance", "f1"],
        [[n, r["n_samples"], m, v["k"], v["recovery"], v["relevance"], v["f1rr"]]
         for n, r in sae.items() for m, v in r["methods"].items()])
    rows = []
    for n, r in mat.items():
        for k, d in r["fixed_k"].items():
            for m, v in d.items():
                if m == "chance_gcm_sizes":
                    rows.append([n, k, "random_modules_of_gcm_sizes", "", v["mean"], v["max"]])
                else:
                    rows.append([n, k, m, v["k"], v["f1"], ""])
        a = r["loglik_aic"]
        rows.append([n, "free", "gcm_loglik_aic", a["k"], a["f1"], ""])
        rows.append([n, "free", "random_modules_of_gcm_loglik_aic_sizes", a["k"],
                     a["chance"]["mean"], a["chance"]["max"]])
        for w in r["wgcna_grid"]:
            rows.append([n, "free",
                         f"wgcna_power{w['power']}_minsize{w['min_module_size']}",
                         w["k"], w["f1"], ""])
    add("curated_modules_chance.csv", [],
        "F1 of the free-running constrained criterion against random partitions "
        "with the same module sizes, with the one-sided permutation p-value.",
        ["dataset", "modules", "f1", "random_mean", "random_max_of_200", "p", "draws"],
        [[n, a["k"], a["f1"], a["chance"]["mean"], a["chance"]["max"],
          a["chance"]["p"], a["chance"]["p_draws"]]
         for n, a in ((n, r["loglik_aic"]) for n, r in mat.items())])
    add("curated_modules_fixed_k.csv", ["tab:matchedk"],
        "F1 with every method asked for the same module count, the WGCNA tuning "
        "grid, and random modules of the same sizes (mean and maximum over "
        "permutations).",
        ["dataset", "requested_modules", "method", "modules", "f1",
         "f1_max_over_permutations"], rows)

    add("module_count_unknown.csv", ["tab:modelsel"],
        "Modules selected and ARI with the true count withheld.",
        ["method", "dataset", "modules", "ari"],
        [[m, i, k, a] for m, d in base["model_selection"].items()
         for i, (k, a) in enumerate(zip(d["k"], d["ari"]))])
    scan = load("benchmark")["meta"]["model_selection_scan_hard"]
    add("model_selection_scan.csv", ["fig:modelsel"],
        "Likelihood and penalized criteria as the module bound is raised.",
        list(scan[0]), [list(s.values()) for s in scan])
    copy("pareto_front.csv", ["fig:pareto"], "Non-dominated partitions.",
         fv / "pareto.csv")
    add("unstructured_genes.csv", [], "ARI with 40 unstructured genes added.",
        ["method", "dataset", "ari"],
        [[m, i, v] for m, vals in
         (base["noise_genes"] | {"memetic_bound_20": base["noise_genes_loose"]["ari"]}).items()
         for i, v in enumerate(vals)])
    add("scaling.csv", ["tab:scaling"], "Mean seconds and ARI over three datasets.",
        ["method", "genes", "seconds", "ari"],
        [[m, n, v["seconds"], v["ari"]] for m, d in load("scaling")["results"].items()
         for n, v in d.items()])
    copy("iris_silhouette.csv", ["fig:iris"], "Silhouette of every sample.",
         fv / "iris_silhouette.csv")
    emp = load("empirical_comparison")["results"]
    keys = [k for k, v in emp["gcm_loglik"].items() if not isinstance(v, (list, dict))]
    add("gse183947_comparison.csv", ["tab:empcomp", "fig:empcomp"],
        "Coherence, enrichment and split-half reproducibility by method.",
        ["method"] + keys, [[m] + [v.get(k, "") for k in keys] for m, v in emp.items()])
    copy("gse183947_modules.csv", ["fig:empirical"],
         "Size, coherence and tissue contrast of every GCM module.",
         RESULTS / "empirical_modules.csv")
    copy("gse183947_eigengenes.csv", ["fig:empirical"],
         "Eigengene value of every sample.", fv / "empirical_eigengenes.csv")
    copy("embedding_synthetic_easy.csv", ["fig:dimred_synth"],
         "PCA and correlation-MDS coordinates.", fv / "dimred_synthetic_easy.csv")
    copy("embedding_gse183947.csv", ["fig:dimred_emp"],
         "PCA and correlation-MDS coordinates.", fv / "dimred_empirical.csv")

    stats, rows = load("paper_statistics"), []
    for fam, t in stats.items():
        for name, v in (t.items() if "p" not in t else [("", t)]):
            rows.append([fam, name, v["n"], v["mean_a"], v["mean_b"], v["diff"],
                         v["p"], v.get("p_holm", "")])
    add("statistical_tests.csv", [],
        "Every Wilcoxon signed-rank test quoted, with means, paired difference, "
        "p-value and Holm-corrected p-value.",
        ["family", "comparison", "n", "mean_first", "mean_second",
         "mean_difference", "p", "p_holm"], rows)
    copy("diagnostics.json", [], "Raw output of the likelihood, rank, modularity "
         "and two-stage experiments.", RESULTS / "diagnostics.json")

    readme = ["S1 Data for \"Genetic Clustering by Metric: metric-guided clustering by",
              "genetic algorithm for correlation-defined modules\"", "",
              "ARI is the adjusted Rand index. 'memetic' is GCM with the constrained",
              "objective and 'factor_auto' GCM with the factor objective and BIC-selected",
              "rank. Method and process names follow the scripts in paper/experiments/.", ""]
    readme += [f"{n}\n    {why}" for n, (_, why) in files.items()]
    out = RESULTS / "S1_Data.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("S1_Data/README.txt", "\n".join(readme) + "\n")
        for n, (text, _) in files.items():
            z.writestr(f"S1_Data/{n}", text)
    unused = [x for x in num if x not in ("tab:metrics",)
              and not any(num[x] + "." in w or num[x] + "," in w
                          for _, w in files.values())]
    if unused:
        raise SystemExit(f"no data file for: {unused}")
    print("\n".join(readme[7:]))
    print(f"-> {out} ({out.stat().st_size/1e3:.0f} kB)")


if __name__ == "__main__":
    main()
