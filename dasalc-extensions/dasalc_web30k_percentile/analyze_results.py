"""Report the baseline, validation comparisons and held-out winner."""
from common import MODES, NAMES, PRIMARY, RESULTS, baseline, read_json, write_json
from evaluate import KS
from features import RAW_FEATURES


def completed_results():
    results = {}
    for mode in MODES:
        path = RESULTS / mode / "result.json"
        if path.is_file():
            results[mode] = read_json(path)
    return results


def compare(results):
    rows = {"Original DASALC": baseline()}
    rows.update({NAMES[mode]: results.get(mode) for mode in MODES})
    original = rows["Original DASALC"]
    base_score = original["validation"][PRIMARY]
    config = original["config"]
    # Widening the input adds two BN vectors and columns to the two input projections.
    expected_params = original["num_parameters"] + RAW_FEATURES * (
        2 + config["hidden_layer_size"] + config["attention_head_size"]
    )
    table = [
        "# MSLR-WEB30K Fold 1",
        "",
        "Validation NDCG excludes all-zero relevance queries. Changes are against the original DASALC.",
        "",
        "| Model | NDCG@1 | NDCG@5 | NDCG@10 | Parameters | Δ NDCG@5 | Relative Δ | Training (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    comparison = {}
    for name, result in rows.items():
        if result is None:
            comparison[name] = {"num_parameters": expected_params, "validation": None, "test": None}
            table.append(f"| {name} | Pending | Pending | Pending | {expected_params:,} | — | — | — |")
            continue
        metrics = result["validation"]
        delta = metrics[PRIMARY] - base_score
        change_pct = 100 * delta / base_score
        training = result["training_seconds"]
        comparison[name] = {
            "validation": metrics, "test": result.get("test"),
            "num_parameters": result["num_parameters"], "training_seconds": training,
            "absolute_change_ndcg5": delta, "relative_change_ndcg5_percent": change_pct,
            "device": result.get("device"),
        }
        ndcgs = " | ".join(f"{metrics[f'ndcg@{k}_excl_invalid']:.6f}" for k in KS)
        table.append(f"| {name} | {ndcgs} | {result['num_parameters']:,} | {delta:+.6f} | "
                     f"{change_pct:+.3f}% | {training:.1f} |")

    table += [
        "",
        "Training times include validation and train-subset scoring each epoch. The archived "
        "baseline time also includes its final scoring passes. Hardware can differ.",
        "",
        "## Test NDCG",
        "",
        "Only the extension selected by validation is evaluated on test.",
        "",
        "| Model | All-zero queries | NDCG@1 | NDCG@5 | NDCG@10 |",
        "|---|---|---:|---:|---:|",
    ]
    for name, row in comparison.items():
        if row["test"] is None:
            continue
        metrics = row["test"]
        for convention, suffix in [("Included as zero", ""), ("Excluded", "_excl_invalid")]:
            scores = " | ".join(f"{metrics[f'ndcg@{k}{suffix}']:.6f}" for k in KS)
            table.append(f"| {name} | {convention} | {scores} |")
    write_json(RESULTS / "comparison.json", comparison)
    report = "\n".join(table) + "\n"
    (RESULTS / "comparison.md").write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    print(compare(completed_results()), end="")
