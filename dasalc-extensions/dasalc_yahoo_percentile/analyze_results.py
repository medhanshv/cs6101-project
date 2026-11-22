"""Summarize validation and held-out Yahoo Set 1 metrics."""
from common import NAMES, PRIMARY, RESULTS, RUN_MODES, read_json, write_json
from evaluate import KS


def completed_results():
    results = {}
    for mode in RUN_MODES:
        path = RESULTS / mode / "result.json"
        if path.is_file():
            results[mode] = read_json(path)
    return results


def metric_cells(metrics):
    return " | ".join(f"{metrics[f'ndcg@{k}_excl_invalid']:.6f}" for k in KS)


def compare(results):
    baseline = results.get("baseline")
    base_score = baseline["validation"][PRIMARY] if baseline else None
    lines = [
        "# Yahoo Learning to Rank Challenge Set 1",
        "",
        "Reported NDCG excludes all-zero relevance queries. JSON contains both conventions.",
        "",
        "## Validation",
        "",
        "| Model | NDCG@1 | NDCG@5 | NDCG@10 | Δ NDCG@5 vs. log1p | Parameters | Training (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    comparison = {}
    for mode in RUN_MODES:
        name = NAMES[mode]
        if mode not in results:
            status = "Optional" if mode == "baseline" else "Pending"
            lines.append(f"| {name} | {status} | — | — | — | — | — |")
            comparison[mode] = None
            continue
        result = results[mode]
        metrics = result["validation"]
        delta = metrics[PRIMARY] - base_score if base_score is not None else None
        change = f"{delta:+.6f}" if delta is not None else "—"
        parameters = result["num_parameters"]
        seconds = result["training_seconds"]
        lines.append(f"| {name} | {metric_cells(metrics)} | {change} | {parameters:,} | {seconds:.1f} |")
        comparison[mode] = {
            "validation": metrics, "test": result["test"], "absolute_change_ndcg5": delta,
            "num_parameters": parameters, "training_seconds": seconds, "device": result["device"],
        }

    lines += ["", "## Test", "", "| Model | NDCG@1 | NDCG@5 | NDCG@10 |", "|---|---:|---:|---:|"]
    for mode, result in comparison.items():
        if result and result["test"] is not None:
            lines.append(f"| {NAMES[mode]} | {metric_cells(result['test'])} |")

    report = "\n".join(lines) + "\n"
    write_json(RESULTS / "comparison.json", comparison)
    (RESULTS / "comparison.md").write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    print(compare(completed_results()), end="")
