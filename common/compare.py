"""Results table: our test NDCG@1/5/10 vs table 3 of the paper, plus a paired t-test of
every model against our LambdaMART. Writes results/table.md.

A model shows up once it has saved results/{dataset}/{model}/best_scores_test.npy
(model = lambdamart, dasalc or dasalc_ens), one score per test row in the cached order.

    python -m common.compare
"""
import sys

import numpy as np

from .data import ROOT, cache_path
from .metrics import ndcg_at_k, paired_ttest

KS = (1, 5, 10)
# table 3 of the paper: NDCG@1, @5, @10 (x100)
PAPER = {
    "lambdamart": {"web30k": (50.73, 49.66, 51.48), "yahoo": (71.88, 74.21, 78.02), "istella": (74.92, 71.24, 76.07)},
    "dasalc": {"web30k": (50.95, 50.92, 52.88), "yahoo": (70.98, 73.76, 77.66), "istella": (72.77, 70.06, 75.30)},
    "dasalc_ens": {"web30k": (51.89, 51.72, 53.73), "yahoo": (71.24, 74.07, 77.97), "istella": (74.40, 71.32, 76.44)},
}
NAMES = {"lambdamart": "λMART_GBM", "dasalc": "DASALC", "dasalc_ens": "DASALC-ens"}
RESULTS = ROOT / "results"


def dataset_table(dataset):
    models = [m for m in PAPER if (RESULTS / dataset / m / "best_scores_test.npy").exists()]
    if not models:
        return []
    with np.load(cache_path(dataset, "test")) as f:
        y, qid = f["y"], f["qid"]

    ndcg = {}  # ndcg[model][zero_query][k] = per query values
    for model in models:
        scores = np.load(RESULTS / dataset / model / "best_scores_test.npy")
        if len(scores) != len(y):
            raise ValueError(f"{dataset}/{model}: {len(scores)} scores for {len(y)} test rows")
        ndcg[model] = {conv: {k: ndcg_at_k(scores, y, qid, k, conv)[0] for k in KS}
                       for conv in ("one", "zero", "skip")}

    lines = [f"### {dataset} (test: {len(ndcg[models[0]]['one'][1]):,} queries)", "",
             "| Model | Metric | Paper | Ours | Ours - Paper | Ours (zero) | Ours (skip) | p vs our λMART |",
             "|---|---|---|---|---|---|---|---|"]
    for model in models:
        paper = PAPER[model].get(dataset)
        for i, k in enumerate(KS):
            ours = {conv: 100 * np.nanmean(ndcg[model][conv][k]) for conv in ndcg[model]}
            paper_str = f"{paper[i]:.2f}" if paper else "-"
            diff_str = f"{ours['one'] - paper[i]:+.2f}" if paper else "-"
            if model != "lambdamart" and "lambdamart" in ndcg:
                p_str = f"{paired_ttest(ndcg[model]['one'][k], ndcg['lambdamart']['one'][k])[1]:.3g}"
            else:
                p_str = "-"
            lines.append(f"| {NAMES[model]} | NDCG@{k} | {paper_str} | {ours['one']:.2f} | {diff_str} "
                         f"| {ours['zero']:.2f} | {ours['skip']:.2f} | {p_str} |")
    return lines + [""]


def make_table():
    """table for every dataset in results/, also saved to results/table.md"""
    lines = ["# Results vs paper (Qin et al., ICLR 2021, Table 3)", "",
             "NDCG ×100 on the test set. *Ours* counts all-zero-label queries as 1 (LightGBM's "
             "convention); *zero* counts them as 0; *skip* leaves them out. "
             "p: two-sided paired t-test over per-query NDCG (convention *one*).", ""]
    datasets = sorted(d.name for d in RESULTS.iterdir() if d.is_dir()) if RESULTS.exists() else []
    for dataset in datasets:
        lines += dataset_table(dataset)
    text = "\n".join(lines)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "table.md").write_text(text + "\n", encoding="utf-8")
    return text


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # otherwise windows can't print the λ
    print(make_table())
    print(f"\nwrote {RESULTS / 'table.md'}")
