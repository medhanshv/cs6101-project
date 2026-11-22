"""Aggregate the KD grid, evaluate its validation winner and render reports."""
import csv
import io
from pathlib import Path
from statistics import mean, stdev
import tempfile

from baseline import load_baseline
from config import HERE, PRIMARY, atomic_json, atomic_text, read_json


def stats(values):
    return {"mean": mean(values), "sample_std": stdev(values) if len(values) > 1 else None}


def rank_runs(results):
    groups = {}
    for result in results:
        spec = result["spec"]
        seed_scores = groups.setdefault((spec["alpha"], spec["temperature"]), {})
        if spec["seed"] in seed_scores:
            raise ValueError("Duplicate grid result")
        seed_scores[spec["seed"]] = result["validation"][PRIMARY]
    ranking = [{"alpha": alpha, "temperature": temperature, "by_seed": by_seed,
                **stats(list(by_seed.values()))}
               for (alpha, temperature), by_seed in groups.items()]
    ranking.sort(key=lambda item: (-item["mean"], item["alpha"], item["temperature"]))
    return [dict(row, rank=rank) for rank, row in enumerate(ranking, 1)]


def evaluate_selected(winner, results, test_path, device):
    import torch
    from config import make_student
    from data import QueryDataset, load_split
    from evaluate import evaluate
    from train import checkpoint_path, valid_metrics

    selected = [r for r in results if (r["spec"]["alpha"], r["spec"]["temperature"])
                == (winner["alpha"], winner["temperature"])]
    by_seed = {}
    dataset = None
    for result in selected:
        spec = result["spec"]
        cache = HERE / "results" / "runs" / spec["id"] / "test.json"
        key = {"test_source": test_path.name, "checkpoint": result["checkpoint_sha256"]}
        try:
            saved = read_json(cache)
            if saved["key"] == key and valid_metrics(saved["test"]):
                by_seed[spec["seed"]] = saved["test"]
                continue
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if dataset is None:
            dataset = QueryDataset(*load_split(test_path))
        cp = torch.load(checkpoint_path(spec["id"]), map_location="cpu", weights_only=True)
        if cp["spec"] != spec or cp["validation"] != result["validation"]:
            raise ValueError(f"Checkpoint metadata does not match run {spec['id']}")
        model = make_student(spec["student"])
        model.load_state_dict(cp["model_state_dict"], strict=True)
        metrics = evaluate(model.to(device), dataset, device, spec["student"]["eval_batch_size"])
        if not valid_metrics(metrics):
            raise ValueError("Test split has invalid metrics")
        by_seed[spec["seed"]] = metrics
        atomic_json(cache, {"key": key, "test": metrics})
    aggregate = {key: stats([m[key] for m in by_seed.values()])
                 for key in next(iter(by_seed.values())) if key.startswith("ndcg@")}
    return {"by_seed": by_seed, "aggregate": aggregate}


def format_stats(record):
    result = f"{record['mean']:.6f}"
    if record["sample_std"] is not None:
        result += f" ± {record['sample_std']:.6f}"
    return result


def draw_plots(folder, results, ranking, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    def save(fig, name):
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            image = Path(tmp) / name
            fig.savefig(image, dpi=140, bbox_inches="tight")
            image.replace(folder / name)
        plt.close(fig)

    alphas = sorted({r["alpha"] for r in ranking})
    temps = sorted({r["temperature"] for r in ranking})
    means = {(r["alpha"], r["temperature"]): r["mean"] for r in ranking}
    matrix = np.array([[means[a, t] for t in temps] for a in alphas])
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            color = "white" if im.norm(value) > 0.55 else "black"
            ax.text(j, i, f"{value:.6f}", color=color, ha="center", va="center")
    ax.set(xticks=range(len(temps)), xticklabels=temps, xlabel="Temperature",
           yticks=range(len(alphas)), yticklabels=alphas, ylabel="Distillation weight α",
           title="Mean validation NDCG@5")
    fig.colorbar(im, ax=ax)
    save(fig, "validation_heatmap.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    fig_gap, gap = plt.subplots(figsize=(7, 5))
    for result in results:
        spec = result["spec"]
        label = f"α={spec['alpha']:g}, T={spec['temperature']:g}, seed={spec['seed']}"
        history = result["history"]
        ax.plot([h["step"] for h in history], [h["validation"][PRIMARY] for h in history],
                label=label)
        gap.scatter(result["train_subset"][PRIMARY], result["validation"][PRIMARY], label=label)
    ax.set(xlabel="Optimizer step", ylabel="Validation NDCG@5", title="Validation learning curves")
    ax.legend(fontsize="small")
    gap.set(xlabel="Training subset NDCG@5", ylabel="Validation NDCG@5",
            title="Best checkpoints")
    gap.legend(fontsize="small")
    save(fig, "validation_learning_curves.png")
    save(fig_gap, "training_vs_validation.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    if paired:
        ax.bar([str(r["seed"]) for r in paired], [r["delta"] for r in paired])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(xlabel="Seed", ylabel="Distilled − undistilled validation NDCG@5")
    else:
        ax.text(0.5, 0.5, "Compatible matched-seed baseline unavailable",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title("Paired distillation improvement")
    save(fig, "paired_improvement.png")


def write_reports(cfg, baseline_path, teacher, results, ranking, test, selection_key):
    folder = HERE / "results"
    winner = ranking[0]
    seeds = sorted(winner["by_seed"])
    baseline, unavailable = load_baseline(baseline_path, cfg, seeds)
    paired = None
    base_stats = None
    delta = None
    if baseline is not None:
        paired = [{"seed": seed, "undistilled": baseline[seed],
                   "distilled": winner["by_seed"][seed],
                   "delta": winner["by_seed"][seed] - baseline[seed]} for seed in seeds]
        base_stats = stats(list(baseline.values()))
        delta = mean([r["delta"] for r in paired])
    lines = [
        "# DASALC cross-feature distillation",
        "",
        "Web30K Fold 1. Rankings use validation NDCG@5 over queries with positive relevance.",
        "Standard deviations are sample SDs across seeds.",
        "",
        "| Model | Validation NDCG@5 |",
        "|---|---:|",
        f"| Global-percentile teacher | {teacher['recorded_ndcg5']:.6f} recorded |",
        f"| Existing undistilled student | {format_stats(base_stats) if base_stats else 'Unavailable'} |",
        f"| Best distilled student | {format_stats(winner)} |",
        "",
        f"Teacher checkpoint reproduced {teacher['validation'][PRIMARY]:.6f} on validation.",
        "",
        "## Validation ranking",
        "",
        "| Rank | α | T | Mean NDCG@5 | Sample SD | " +
        " | ".join(f"Seed {seed}" for seed in seeds) + " |",
        "|---:|---:|---:|---:|---:|" + "---:|" * len(seeds),
    ]
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["rank", "alpha", "temperature", "mean_ndcg5", "sample_std",
                     *(f"seed_{seed}" for seed in seeds)])
    for row in ranking:
        values = [row["by_seed"][seed] for seed in seeds]
        sd = row["sample_std"]
        writer.writerow([row["rank"], row["alpha"], row["temperature"], row["mean"], sd, *values])
        columns = [str(row["rank"]), f"{row['alpha']:g}", f"{row['temperature']:g}",
                   f"{row['mean']:.6f}", f"{sd:.6f}" if sd is not None else "—",
                   *(f"{v:.6f}" for v in values)]
        lines.append("| " + " | ".join(columns) + " |")
    lines.extend(["", "## Matched-seed improvement", ""])
    if paired is None:
        lines.append(unavailable)
    else:
        lines.extend(["| Seed | Undistilled | Distilled | Δ KD |", "|---:|---:|---:|---:|"])
        for row in paired:
            lines.append(f"| {row['seed']} | {row['undistilled']:.6f} | "
                         f"{row['distilled']:.6f} | {row['delta']:+.6f} |")
        lines.extend(["", f"Mean paired improvement **{delta:+.6f}**."])
    lines.extend(["", "## Test results for the validation winner", "",
                  f"Selected α = {winner['alpha']:g}, T = {winner['temperature']:g}.", "",
                  "| Metric | Including all queries | Excluding all-zero queries |",
                  "|---|---:|---:|"])
    for k in (1, 5, 10):
        metric = f"ndcg@{k}"
        lines.append(f"| NDCG@{k} | {format_stats(test['aggregate'][metric])} | "
                     f"{format_stats(test['aggregate'][metric + '_excl_invalid'])} |")
    lines.extend(["", "The matched differences describe these runs. The default two-seed grid "
                  "provides limited evidence about variability across seeds.", "",
                  "![Validation heatmap](validation_heatmap.png)", "",
                  "![Validation learning curves](validation_learning_curves.png)", "",
                  "![Training and validation comparison](training_vs_validation.png)", "",
                  "![Paired improvement](paired_improvement.png)", ""])
    draw_plots(folder, results, ranking, paired)
    atomic_text(folder / "ranking.csv", output.getvalue())
    atomic_text(folder / "comparison.md", "\n".join(lines))
    atomic_json(folder / "summary.json",
                {"grid_fingerprint": selection_key, "student": cfg, "teacher": teacher,
                 "ranking": ranking, "winner": winner, "test": test,
                 "baseline": {"by_seed": baseline, "stats": base_stats, "unavailable": unavailable},
                 "paired_improvements": paired, "mean_paired_improvement": delta})


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Regenerate reports for the last completed grid.")
    parser.add_argument("--baseline-results", type=Path)
    args = parser.parse_args()
    import fcntl
    from train import completed, result_dir

    with (HERE / "results" / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = read_json(HERE / "results" / "summary.json")
        progress = read_json(HERE / "results" / "progress.json")
        if summary["grid_fingerprint"] != progress["grid_fingerprint"]:
            raise ValueError("Current grid is incomplete. Finish it before regenerating reports.")
        results = []
        for rid in progress["planned"]:
            obj = completed(read_json(result_dir(rid) / "config.json"))
            if obj is None:
                raise ValueError(f"Run {rid} is incomplete or invalid")
            results.append(obj)
        # JSON object keys are strings. This report uses integer seed IDs.
        ranking = rank_runs(results)
        write_reports(summary["student"], args.baseline_results, summary["teacher"],
                      results, ranking, summary["test"], summary["grid_fingerprint"])


if __name__ == "__main__":
    main()
