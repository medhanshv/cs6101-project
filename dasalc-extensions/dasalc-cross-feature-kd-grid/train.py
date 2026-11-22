"""Train one student on a single isolated GPU using frozen teacher predictions."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import Subset

from config import (HERE, PRIMARY, atomic_json, file_sha256, make_student, read_json)
from data import QueryDataset, load_split, make_loader
from evaluate import KS, evaluate
from losses import combined_loss

LOSS_NAMES = ("total", "ranking", "kd_raw", "kd_scaled")


def valid_metrics(metrics, require_positive=True):
    return (all(type(metrics[key]) in (int, float) and math.isfinite(metrics[key])
                and 0 <= metrics[key] <= 1.000001
                for k in KS for key in (f"ndcg@{k}", f"ndcg@{k}_excl_invalid"))
            and 0 <= metrics["num_invalid_queries"] <= metrics["num_queries"]
            and metrics["num_queries"] > 0
            and (not require_positive or metrics["num_invalid_queries"] < metrics["num_queries"]))


def result_dir(run_id):
    return HERE / "results" / "runs" / run_id


def checkpoint_path(run_id):
    return HERE / "checkpoints" / run_id / "best.pt"


def completed(spec):
    """The result is the commit marker, bound to an intact checkpoint by hash."""
    try:
        obj = read_json(result_dir(spec["id"]) / "result.json")
        best = checkpoint_path(spec["id"])
        if (obj["status"] == "completed" and obj["spec"] == spec
                and read_json(result_dir(spec["id"]) / "config.json") == spec
                and valid_metrics(obj["validation"]) and valid_metrics(obj["train_subset"], require_positive=False)
                and type(obj["best_epoch"]) is int and 0 < obj["best_epoch"] <= len(obj["history"])
                and 0 < obj["best_step"] <= obj["total_steps"] <= spec["student"]["max_steps"]
                and obj["num_parameters"] > 0 and obj["duration_seconds"] >= 0
                and all(math.isfinite(obj["best_epoch_losses"][key]) for key in LOSS_NAMES)
                and obj["checkpoint_sha256"] == file_sha256(best)):
            return obj
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return None


def use_reference_precision():
    # The residual baseline and teacher preflight used FP32 tensors with TF32 enabled.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def isolated_device():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA GPU in this worker")
    print(f"[gpu] {torch.cuda.get_device_name(0)} CUDA_VISIBLE_DEVICES="
          f"{os.getenv('CUDA_VISIBLE_DEVICES', '<unset>')}", flush=True)
    return torch.device("cuda:0")


def train(spec, train_path, vali_path, teacher_scores_path, device, workers):
    rid, cfg = spec["id"], spec["student"]
    seed = spec["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        use_reference_precision()
        torch.cuda.manual_seed_all(seed)
    folder = result_dir(rid)
    path = checkpoint_path(rid)
    path.parent.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").unlink(missing_ok=True)
    atomic_json(folder / "config.json", spec)
    train_arrays = load_split(train_path)
    teacher_scores = np.load(teacher_scores_path, mmap_mode="r", allow_pickle=False)
    train_ds = QueryDataset(*train_arrays, cfg["train_list_size"], teacher_scores)
    val_ds = QueryDataset(*load_split(vali_path))
    full_train = QueryDataset(*train_arrays)
    rng = np.random.default_rng(12345)
    subset_size = min(cfg["train_eval_queries"], len(full_train))
    subset = Subset(full_train, sorted(rng.choice(len(full_train), subset_size, replace=False).tolist()))
    loader = make_loader(train_ds, cfg["batch_size"], shuffle=True, num_workers=workers)
    model = make_student(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    start = time.perf_counter()
    steps = 0
    stale = 0
    best_score = patience_score = -math.inf
    history = []
    best = None
    with (folder / "history.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, cfg["max_epochs"] + 1):
            model.train()
            sums = torch.zeros(len(LOSS_NAMES), device=device)
            batches = 0
            for _, x, y, mask, t in loader:
                x, y, mask, t = (a.to(device, non_blocking=True) for a in (x, y, mask, t))
                optimizer.zero_grad(set_to_none=True)
                losses = combined_loss(model(x, mask), t, y, mask,
                                       spec["alpha"], spec["temperature"])
                values = torch.stack([loss.detach() for loss in losses])
                if not bool(torch.isfinite(values).all()):
                    raise FloatingPointError(f"Non-finite loss at step {steps + 1}")
                losses[0].backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                finite = torch.stack([torch.isfinite(g).all() for g in grads]).all()
                if not bool(finite):
                    raise FloatingPointError(f"Non-finite gradient at step {steps + 1}")
                optimizer.step()
                steps += 1
                batches += 1
                sums += values
                if steps >= cfg["max_steps"]:
                    break
            validation = evaluate(model, val_ds, device, cfg["eval_batch_size"])
            train_subset = evaluate(model, subset, device, cfg["eval_batch_size"])
            if not (valid_metrics(validation) and valid_metrics(train_subset, require_positive=False)):
                raise ValueError("Evaluation requires at least one positive-relevance query")
            row = {"epoch": epoch, "step": steps, "validation": validation,
                   "train_subset": train_subset,
                   "losses": dict(zip(LOSS_NAMES, (sums / batches).tolist())),
                   "elapsed_seconds": time.perf_counter() - start}
            history.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            score = validation[PRIMARY]
            print(f"epoch={epoch} step={steps} val_ndcg5={score:.6f} "
                  f"train_ndcg5={train_subset[PRIMARY]:.6f} losses={row['losses']}", flush=True)
            if score > best_score:
                best, best_score = row, score
                if not all(bool(torch.isfinite(tensor).all()) for tensor in model.state_dict().values()):
                    raise FloatingPointError(f"Non-finite checkpoint state at step {steps}")
                tmp = path.with_suffix(".tmp")
                torch.save({"spec": spec, "validation": validation, "epoch": epoch, "step": steps,
                            "model_state_dict": model.state_dict()}, tmp)
                os.replace(tmp, path)
            if score > patience_score + cfg["min_delta"]:
                patience_score, stale = score, 0
            else:
                stale += 1
            if steps >= cfg["max_steps"] or stale >= cfg["patience"]:
                break
    result = {"status": "completed", "spec": spec, "selection_metric": PRIMARY,
              "num_parameters": sum(p.numel() for p in model.parameters()),
              "duration_seconds": time.perf_counter() - start, "best_epoch": best["epoch"],
              "best_step": best["step"], "total_steps": steps, "validation": best["validation"],
              "train_subset": best["train_subset"], "best_epoch_losses": best["losses"],
              "history": history, "checkpoint_sha256": file_sha256(path)}
    atomic_json(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("vali", type=Path)
    parser.add_argument("teacher_scores", type=Path)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    train(read_json(args.spec), args.train, args.vali, args.teacher_scores,
          isolated_device(), args.workers)


if __name__ == "__main__":
    main()
