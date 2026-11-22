"""Train one fixed DASALC extension on training and validation data."""
import random
import time

import numpy as np
import torch
from torch.utils.data import Subset

from common import PRIMARY, read_json, write_json
from data import QueryDataset, make_loader
from evaluate import evaluate, softmax_ranking_loss
from model import DASALC, count_parameters

TRAIN_SUBSET_SEED = 12345
MODEL_FIELDS = (
    "num_features", "hidden_layer_size", "num_dnn_layers", "num_attention_layers",
    "num_attention_heads", "attention_head_size", "noise_sigma", "dnn_dropout",
    "attention_dropout", "bn_momentum",
)


def build_model(config, device):
    return DASALC(**{name: config[name] for name in MODEL_FIELDS}).to(device, dtype=torch.float32)


def setup_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # The reference's FP32 mode enables TF32 for eligible CUDA operations.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def load_checkpoint(directory, device):
    checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    if checkpoint["config"] != read_json(directory / "config.json"):
        raise ValueError(f"Checkpoint configuration mismatch in {directory}")
    model = build_model(checkpoint["config"], device)
    model.load_state_dict(checkpoint["model"])
    return model


def train(config, train_cache, validation_cache, directory, device):
    setup_run(config["seed"])
    write_json(directory / "config.json", config)
    train_set = QueryDataset(train_cache, config["train_list_size"])
    validation_set = QueryDataset(validation_cache)
    train_loader = make_loader(train_set, config["batch_size"], device, shuffle=True,
                               workers=config["loader_workers"])
    validation_loader = make_loader(validation_set, config["eval_batch_size"], device)

    full_train = QueryDataset(train_cache)
    rng = np.random.default_rng(TRAIN_SUBSET_SEED)
    sample_size = min(config["train_eval_queries"], len(full_train))
    sample = np.sort(rng.choice(len(full_train), size=sample_size, replace=False)).tolist()
    subset_loader = make_loader(Subset(full_train, sample), config["eval_batch_size"], device)

    model = build_model(config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    num_parameters = count_parameters(model)
    print(f"[train] {num_parameters:,} parameters, {len(train_set):,} training queries, "
          f"{len(validation_set):,} validation queries, {len(train_loader)} steps/epoch")

    best = None
    best_score = -float("inf")
    stale = step = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, config["max_epochs"] + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        batches = 0
        for features, labels, mask in train_loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = softmax_ranking_loss(model(features, mask), labels, mask)
            batch_loss = loss.detach().item()
            if not np.isfinite(batch_loss):
                raise RuntimeError(f"Nonfinite loss at training step {step + 1}")
            loss.backward()
            optimizer.step()

            loss_sum += batch_loss
            batches += 1
            step += 1
            if step >= config["max_steps"]:
                break

        validation = evaluate(model, validation_loader, device)
        train_subset = evaluate(model, subset_loader, device)
        if validation["num_queries"] == validation["num_invalid_queries"]:
            raise ValueError("Validation split has no queries with positive relevance.")
        entry = {
            "epoch": epoch, "step": step, "train_loss": loss_sum / batches,
            "validation": validation, "train_subset": train_subset,
            "seconds": time.perf_counter() - epoch_start,
        }
        history.append(entry)
        score = validation[PRIMARY]
        print(f"[epoch {epoch:03d} step {step:05d}] loss={entry['train_loss']:.5f} "
              f"vali@5={score:.6f} train_subset@5={train_subset[PRIMARY]:.6f} "
              f"({entry['seconds']:.1f}s)", flush=True)

        # Use the same checkpoint and early-stopping rule for all runs.
        if validation["ndcg@5"] > best_score + config["min_delta"]:
            best_score = validation["ndcg@5"]
            best = entry
            stale = 0
            temporary = directory / "best.pt.tmp"
            torch.save({"config": config, "model": model.state_dict(),
                        "epoch": epoch, "step": step, "validation": validation}, temporary)
            temporary.replace(directory / "best.pt")
        else:
            stale += 1
        write_json(directory / "history.json", history)
        if step >= config["max_steps"] or stale >= config["patience"]:
            break

    seconds = time.perf_counter() - started
    result = {
        "config": config, "num_parameters": num_parameters, "best_epoch": best["epoch"],
        "best_step": best["step"], "total_steps": step, "validation": best["validation"],
        "train_subset": best["train_subset"], "training_seconds": seconds,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": str(torch.__version__), "checkpoint": "best.pt",
        "history_file": "history.json", "test": None,
    }
    write_json(directory / "result.json", result)
    print(f"[result] best epoch {best['epoch']}, validation NDCG@5 {best['validation'][PRIMARY]:.6f}")
    return result
