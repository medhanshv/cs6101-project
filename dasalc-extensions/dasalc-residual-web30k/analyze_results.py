#!/usr/bin/env python3
"""Summarize residual search, compare with original baseline, and save 4 plots."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from io_utils import read_json

ROOT = Path(__file__).resolve().parent
PRIMARY = "ndcg@5_excl_invalid"
REFERENCE = {
    "source": "baseline values supplied with the experiment instructions",
    "num_dnn_layers": 2,
    "hidden_layer_size": 512,
    "noise_sigma": 0.5,
    "num_parameters": 987501,
    "validation_ndcg5_excl_invalid": 0.501338,
    "test_ndcg5_excl_invalid": 0.501359,
}


def _walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def _get_metric(node, split: str):
    nested = node.get(split, {})
    if isinstance(nested, dict):
        for key in (PRIMARY, "ndcg5_excl_invalid", "ndcg_at_5_excl_invalid"):
            if isinstance(nested.get(key), (int, float)):
                return float(nested[key])
    for key in (f"{split}_ndcg@5_excl_invalid", f"best_{split}_ndcg5"):
        if isinstance(node.get(key), (int, float)):
            return float(node[key])
    return None


def baseline_reference(path: Path | None):
    """Extract original non-residual (L=2,H=512,sigma=.5) if provided.

    Different legacy search launchers use different JSON shapes; support both
    embedded per-run records and a direct baseline dict. Never retrain baseline.
    """
    reference = dict(REFERENCE)
    if path is None:
        return reference, None
    if not path.is_file():
        return reference, f"baseline JSON not found: {path}; using supplied reference values"
    payload = read_json(path)
    matches = []
    for obj in _walk(payload):
        config = obj.get("config", obj)
        if not isinstance(config, dict):
            continue
        layers = config.get("num_dnn_layers", config.get("layers"))
        hidden = config.get("hidden_layer_size", config.get("hidden"))
        sigma = config.get("noise_sigma", config.get("sigma"))
        if layers != 2 or hidden != 512 or sigma is None or abs(float(sigma) - 0.5) > 1e-9:
            continue
        val = _get_metric(obj, "validation")
        if val is None:
            val = _get_metric(obj, "vali")
        if val is None:
            continue
        matches.append((val, obj))
    if not matches:
        # Direct metadata that specifies the baseline as a single object.
        direct = payload.get("baseline", {}) if isinstance(payload, dict) else {}
        if isinstance(direct, dict) and isinstance(
                direct.get("validation_ndcg5_excl_invalid"), (int, float)):
            reference.update(direct)
            reference["source"] = str(path.resolve())
            return reference, None
        return reference, (f"could not identify non-residual L2/H512/sigma0.5 "
                           f"baseline in {path}; using supplied values")
    val, obj = max(matches, key=lambda pair: pair[0])
    reference["validation_ndcg5_excl_invalid"] = val
    test = _get_metric(obj, "test")
    if test is not None:
        reference["test_ndcg5_excl_invalid"] = test
    params = obj.get("num_parameters")
    if isinstance(params, int):
        reference["num_parameters"] = params
    reference["source"] = str(path.resolve())
    reference["full_source_entry"] = obj
    return reference, None


def completed_runs(root: Path):
    entries = []
    run_root = root / "results" / "runs"
    for path in sorted(run_root.glob("*/result.json")):
        obj = read_json(path)
        if obj.get("status") == "completed":
            entries.append(obj)
    return sorted(entries, key=lambda r: r["validation"][PRIMARY], reverse=True)


def _format(value, places=6):
    if value is None:
        return "—"
    return f"{value:.{places}f}"


def _plots(runs: list, plot_dir: Path):
    plot_dir.mkdir(parents=True, exist_ok=True)
    if not runs:
        return

    # 1. NDCG vs depth, independent series for H and sigma.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for hidden in (512, 1024):
        for sigma in (0.5, 1.0):
            subset = sorted((r for r in runs
                             if r["config"]["hidden_layer_size"] == hidden
                             and r["config"]["noise_sigma"] == sigma),
                            key=lambda r: r["config"]["num_dnn_layers"])
            if subset:
                ax.plot([r["config"]["num_dnn_layers"] for r in subset],
                        [r["validation"][PRIMARY] for r in subset],
                        marker="o", label=f"H={hidden}, σ={sigma}")
    ax.set(xlabel="Residual pointwise DNN blocks", ylabel="Validation NDCG@5 (excl. invalid)",
           title="Residual DASALC: ranking quality versus depth")
    ax.set_xticks([2, 3, 4, 5, 6]); ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(plot_dir / "ndcg_vs_layers.png", dpi=180)
    plt.close(fig)

    # 2. Scaling by trainable parameter count.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for hidden in (512, 1024):
        for sigma in (0.5, 1.0):
            subset = [r for r in runs if r["config"]["hidden_layer_size"] == hidden
                      and r["config"]["noise_sigma"] == sigma]
            if subset:
                ax.scatter([r["num_parameters"] for r in subset],
                           [r["validation"][PRIMARY] for r in subset],
                           label=f"H={hidden}, σ={sigma}", s=48)
    ax.set(xlabel="Trainable parameters", ylabel="Validation NDCG@5 (excl. invalid)",
           title="Residual DASALC: ranking quality versus model size")
    ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(plot_dir / "ndcg_vs_parameters.png", dpi=180); plt.close(fig)

    # 3. Representative convergence curves: best run at depths 2, 4, 6,
    # or best distinct-depth alternatives if some have failed.
    representatives = []
    for depth in (2, 4, 6, 3, 5):
        match = next((r for r in runs if r["config"]["num_dnn_layers"] == depth), None)
        if match is not None:
            representatives.append(match)
        if len(representatives) >= 3:
            break
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for r in representatives:
        hist = r.get("history", [])
        ax.plot([x["step"] for x in hist],
                [x["vali_" + PRIMARY] for x in hist],
                marker=".", markersize=3, label=r["run_id"])
    ax.set(xlabel="Optimizer step", ylabel="Validation NDCG@5 (excl. invalid)",
           title="Training convergence: representative depths")
    ax.grid(alpha=0.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(plot_dir / "convergence.png", dpi=180); plt.close(fig)

    # 4. Train-subset vs validation across training for the best model.
    best = runs[0]
    hist = best.get("history", [])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    steps = [row["step"] for row in hist]
    val = [row["vali_" + PRIMARY] for row in hist]
    train = [row.get("train_subset_" + PRIMARY) for row in hist]
    ax.plot(steps, val, marker=".", label="Validation (full query list)")
    if all(v is not None for v in train) and len(train) > 0:
        ax.plot(steps, train, marker=".", label="Train (fixed 2,000-query subset)")
    ax.set(xlabel="Optimizer step", ylabel="NDCG@5 (excl. invalid)",
           title=f"Training/validation gap: {best['run_id']}")
    ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(plot_dir / "train_vs_validation.png", dpi=180); plt.close(fig)


def analyze(root: Path = ROOT, baseline_json: Path | None = None,
            generate_plots: bool = True):
    root = Path(root).expanduser().resolve()
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    baseline, warning = baseline_reference(baseline_json)
    runs = completed_runs(root)

    csv_columns = ["rank", "run_id", "layers", "hidden", "sigma", "parameters",
                   "best_val_ndcg5_excl", "best_val_ndcg5_incl", "best_step",
                   "best_epoch", "duration_seconds", "total_steps", "status"]
    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        for rank, r in enumerate(runs, 1):
            c = r["config"]
            writer.writerow({
                "rank": rank, "run_id": r["run_id"],
                "layers": c["num_dnn_layers"], "hidden": c["hidden_layer_size"],
                "sigma": c["noise_sigma"], "parameters": r["num_parameters"],
                "best_val_ndcg5_excl": r["validation"][PRIMARY],
                "best_val_ndcg5_incl": r["validation"]["ndcg@5"],
                "best_step": r["best_step"], "best_epoch": r["best_epoch"],
                "duration_seconds": r["duration_seconds"],
                "total_steps": r["total_steps"], "status": "completed",
            })

    lines = ["# Residual DASALC — Web30K Fold 1", "",
             "Ranked by **validation NDCG@5 excluding all-zero-relevance queries**.",
             "Training and validation use full query lists for evaluation; "
             "training optimization truncates lists to 200 documents.", "",
             "| Rank | Layers | Hidden | σ | Parameters | Best val NDCG@5 | "
             "Best step | Best epoch | Time (min) |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rank, r in enumerate(runs, 1):
        c = r["config"]
        lines.append(
            f"| {rank} | {c['num_dnn_layers']} | {c['hidden_layer_size']} | "
            f"{c['noise_sigma']:.1f} | {r['num_parameters']:,} | "
            f"{r['validation'][PRIMARY]:.6f} | {r['best_step']} | "
            f"{r['best_epoch']} | {r['duration_seconds'] / 60:.1f} |"
        )
    if not runs:
        lines.append("| — | — | — | — | — | — | — | — | — |")

    failures = sorted((results_dir / "runs").glob("*/failure.json"))
    lines += ["", f"Completed configurations: **{len(runs)}/20**. "
              f"Recorded failure files: **{len(failures)}**.", ""]
    if failures:
        lines += ["## Failed attempts", ""]
        for path in failures:
            failure = read_json(path)
            if not (path.parent / "result.json").exists():
                lines.append(f"- `{failure.get('run_id', path.parent.name)}`: "
                             f"{failure.get('error', 'unknown error')}")
        lines.append("")

    if warning:
        lines.extend([f"**Baseline import note:** {warning}", ""])
    lines += ["## Non-residual reference", "",
              f"Source: {baseline['source']}", "",
              f"- Layers = {baseline['num_dnn_layers']}, H = "
              f"{baseline['hidden_layer_size']}, σ = {baseline['noise_sigma']}",
              f"- Parameters = {baseline['num_parameters']:,}",
              f"- Validation NDCG@5 (excl. invalid) = "
              f"{baseline['validation_ndcg5_excl_invalid']:.6f}",
              f"- Test NDCG@5 (excl. invalid) = "
              f"{baseline['test_ndcg5_excl_invalid']:.6f}", ""]
    if runs:
        best = runs[0]
        val = best["validation"][PRIMARY]
        delta = val - baseline["validation_ndcg5_excl_invalid"]
        relative = 100.0 * delta / baseline["validation_ndcg5_excl_invalid"]
        lines.extend([
            "## Best residual configuration", "",
            f"**{best['run_id']}** — best validation NDCG@5 = **{val:.6f}**.", "",
            f"Validation improvement vs original baseline: "
            f"**{delta:+.6f}** absolute, **{relative:+.2f}%** relative.", "",
            "Validation metrics (including all-zero queries as zero / excluding them):", "",
        ])
        for k in (1, 5, 10):
            lines.append(
                f"- NDCG@{k}: {best['validation'][f'ndcg@{k}']:.6f} / "
                f"{best['validation'][f'ndcg@{k}_excl_invalid']:.6f}"
            )
        lines.append("")
        test_path = results_dir / "best_test.json"
        if test_path.exists():
            test = read_json(test_path)
            if test.get("run_id") == best["run_id"]:
                metrics = test["test"]
                t5 = metrics[PRIMARY]
                delta_test = t5 - baseline["test_ndcg5_excl_invalid"]
                rel_test = 100 * delta_test / baseline["test_ndcg5_excl_invalid"]
                lines += ["### Held-out test: selected checkpoint ONLY", "",
                          f"Test NDCG@5 (excl. invalid): **{t5:.6f}**; "
                          f"delta **{delta_test:+.6f}**, relative **{rel_test:+.2f}%**.", ""]
                for k in (1, 5, 10):
                    lines.append(
                        f"- NDCG@{k}: with all-zero queries = "
                        f"{metrics[f'ndcg@{k}']:.6f}; excluding = "
                        f"{metrics[f'ndcg@{k}_excl_invalid']:.6f}"
                    )
                lines.append("")
            else:
                lines += ["Held-out test not evaluated for current best run yet.", ""]
        else:
            lines += ["Held-out test not evaluated yet.", ""]

    lines += ["## Interpretation", "",
              "Compare the curves to assess depth, width and noise. "
              "These are single-seed observations, **not** evidence of statistical "
              "significance. Do not use test metrics to select a configuration.", "",
              "Plots: `plots/ndcg_vs_layers.png`, `plots/ndcg_vs_parameters.png`, "
              "`plots/convergence.png`, `plots/train_vs_validation.png`.", ""]
    (results_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    if generate_plots:
        _plots(runs, results_dir / "plots")
    print(f"[analysis] completed={len(runs)}; saved {results_dir / 'summary.md'}", flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--baseline-json", type=Path,
                        help="path to original NON-residual search_results.json")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    analyze(args.output_root, args.baseline_json, not args.no_plots)


if __name__ == "__main__":
    main()
