#!/usr/bin/env python3
"""Single matched non-residual ablation using the residual project's own trainer.

Default: L=4, H=512, sigma=0.5, on MSLR-WEB30K Fold 1.
Only TRAIN and VALIDATION are accessed; the test set remains held out.
Existing residual training/checkpoints/search_results.json are untouched.
"""
from __future__ import annotations

import argparse
import gc
import traceback
from pathlib import Path

import torch

from data import DEFAULT_DATA_DIR, load_split
from io_utils import atomic_json_dump, read_json
from train import PRIMARY_METRIC, TrainConfig, run_id, train_one_config

PROJECT = Path(__file__).resolve().parent


def completed_result(path: Path):
    if not path.is_file():
        return None
    result = read_json(path)
    if (result.get("status") == "completed" and
            Path(result.get("checkpoint", "")).is_file()):
        return result
    return None


def write_comparison(root: Path, cfg: TrainConfig, nonres: dict) -> None:
    nonres_id = run_id(cfg)
    residual_id = nonres_id.replace("nonresidual_", "residual_", 1)
    residual = completed_result(root / "results" / "runs" / residual_id / "result.json")

    val_nonres = float(nonres["validation"][PRIMARY_METRIC])
    data = {
        "metric": PRIMARY_METRIC,
        "configuration": {"layers": cfg.num_dnn_layers,
                          "hidden": cfg.hidden_layer_size,
                          "sigma": cfg.noise_sigma},
        "nonresidual": {
            "run_id": nonres_id,
            "validation_ndcg5": val_nonres,
            "num_parameters": nonres["num_parameters"],
            "best_epoch": nonres["best_epoch"],
            "best_step": nonres["best_step"],
            "result_path": str((root / "results" / "ablations" / nonres_id / "result.json").resolve()),
        },
        "residual": None,
        "delta_residual_minus_nonresidual": None,
    }
    lines = [
        "# Matched DASALC pointwise residual ablation", "",
        f"Configuration: L={cfg.num_dnn_layers}, H={cfg.hidden_layer_size}, "
        f"sigma={cfg.noise_sigma}; identical training settings and seed.", "",
        f"Primary metric: validation `{PRIMARY_METRIC}` (all-zero queries excluded).", "",
        "| Variant | Validation NDCG@5 | Parameters | Best step |",
        "|---|---:|---:|---:|",
        (f"| No residual | {val_nonres:.6f} | {nonres['num_parameters']:,} "
         f"| {nonres['best_step']} |"),
    ]
    if residual is not None:
        val_res = float(residual["validation"][PRIMARY_METRIC])
        delta = val_res - val_nonres
        data["residual"] = {
            "run_id": residual_id,
            "validation_ndcg5": val_res,
            "num_parameters": residual["num_parameters"],
            "best_epoch": residual["best_epoch"],
            "best_step": residual["best_step"],
        }
        data["delta_residual_minus_nonresidual"] = delta
        lines.extend([
            (f"| Residual | {val_res:.6f} | {residual['num_parameters']:,} "
             f"| {residual['best_step']} |"),
            "",
            f"**Residual − non-residual = {delta:+.6f} NDCG@5**.",
            "",
            "The residual variant has a learned first-block projection and therefore "
            "additional parameters. A single-seed comparison is not a significance test.",
        ])
    else:
        lines.extend([
            "", f"Residual result `{residual_id}` not yet found as a completed run.",
            "Re-run this script after the residual result appears to refresh the comparison.",
        ])

    ablation_dir = root / "results" / "ablations" / nonres_id
    atomic_json_dump(data, ablation_dir / "comparison.json")
    (ablation_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[comparison] {ablation_dir / 'comparison.md'}", flush=True)
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    cfg = TrainConfig(num_dnn_layers=args.layers, hidden_layer_size=args.hidden,
                      noise_sigma=args.sigma, pointwise_residual=False)
    rid = run_id(cfg)
    root = PROJECT
    run_dir = root / "results" / "ablations" / rid
    checkpoint_dir = root / "checkpoints" / "ablations" / rid
    log_path = root / "logs" / "ablations" / f"{rid}.log"
    result_path = run_dir / "result.json"
    failure_path = run_dir / "failure.json"
    run_dir.mkdir(parents=True, exist_ok=True)

    result = completed_result(result_path)
    if result is not None:
        print(f"[ablation] SKIP already completed: {rid}", flush=True)
    elif failure_path.exists() and not args.retry_failed:
        raise RuntimeError(f"Previous attempt failed: {failure_path}. "
                           "Re-run with --retry-failed to retry.")
    else:
        failure_path.unlink(missing_ok=True)
        device = torch.device(args.device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but no GPU is visible to PyTorch")
            if device.index is not None and device.index >= torch.cuda.device_count():
                raise RuntimeError(f"{args.device} is not visible to PyTorch")
        print(f"[ablation] START {rid} device={device}", flush=True)
        try:
            # Intentionally do NOT load test: same validation-only path as residual search.
            splits = {split: load_split(args.data_dir, split)
                      for split in ("train", "vali")}
            result = train_one_config(
                cfg, splits, device, run_dir, checkpoint_dir, log_path,
                loader_workers=args.loader_workers)
        except Exception as exc:
            atomic_json_dump({
                "status": "failed", "run_id": rid,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()}, failure_path)
            raise
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_comparison(root, cfg, result)


if __name__ == "__main__":
    main()
