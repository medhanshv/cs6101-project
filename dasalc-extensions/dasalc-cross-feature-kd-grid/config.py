"""Resolve a student configuration and identify the artifacts that use it."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
LTR_ROOT = HERE.parents[1]
PRIMARY = "ndcg@5_excl_invalid"
METRIC_DEFINITION = "validation NDCG@5 excluding all-zero-relevance queries"
VERSION = 1

MODEL_KEYS = (
    "num_features", "num_dnn_layers", "hidden_layer_size", "pointwise_residual",
    "num_attention_layers", "num_attention_heads", "attention_head_size", "noise_sigma",
    "dnn_dropout", "attention_dropout", "use_input_bn", "use_attention", "use_log1p",
    "bn_momentum", "cross_mode",
)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def atomic_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_config(path):
    cfg = read_json(path)
    if not isinstance(cfg, dict):
        raise ValueError("Student configuration must be a JSON object")
    keys = set(MODEL_KEYS) | {
        "dataset", "fold", "optimizer", "learning_rate", "max_steps", "max_epochs",
        "patience", "min_delta", "batch_size", "eval_batch_size", "train_list_size",
        "train_eval_queries", "precision", "loss_reduction",
    }
    if keys != cfg.keys():
        raise ValueError(f"Student config missing {sorted(keys - cfg.keys())}, "
                         f"unknown {sorted(cfg.keys() - keys)}")
    for key in ("num_features", "num_dnn_layers", "hidden_layer_size", "num_attention_layers",
                "num_attention_heads", "attention_head_size", "fold", "max_steps",
                "max_epochs", "patience", "batch_size", "eval_batch_size", "train_eval_queries"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg["train_list_size"]) is not int or not 1 <= cfg["train_list_size"] <= 200:
        raise ValueError("train_list_size must be an integer in [1, 200]")
    for key in ("pointwise_residual", "use_input_bn", "use_attention", "use_log1p"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key in ("noise_sigma", "dnn_dropout", "attention_dropout",
                "bn_momentum", "learning_rate", "min_delta"):
        if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if not (cfg["learning_rate"] > 0 and 0 < cfg["bn_momentum"] <= 1
            and max(cfg["dnn_dropout"], cfg["attention_dropout"]) < 1):
        raise ValueError("Invalid learning_rate, bn_momentum, or dropout")
    if (cfg["dataset"], cfg["fold"], cfg["num_features"]) != ("web30k", 1, 136):
        raise ValueError("This experiment uses only Web30K Fold 1 with 136 student inputs")
    if (cfg["optimizer"], cfg["precision"], cfg["loss_reduction"]) != ("adam", "fp32", "tfr"):
        raise ValueError("Use Adam, FP32 and TF-Ranking mean reduction for this experiment")
    if cfg["cross_mode"] not in ("latent_cross", "concat"):
        raise ValueError("cross_mode must be latent_cross or concat")
    return cfg


def make_student(cfg):
    from model import DASALC

    return DASALC(**{key: cfg[key] for key in MODEL_KEYS})
