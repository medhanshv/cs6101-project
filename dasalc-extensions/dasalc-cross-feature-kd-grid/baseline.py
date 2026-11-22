"""Import compatible undistilled results without accepting aggregate substitutes."""
import csv
import math
from pathlib import Path

from config import METRIC_DEFINITION, PRIMARY, read_json


def check_config(candidate, student):
    candidate = dict(candidate)
    if "pointwise_residual" not in candidate and "use_residual" in candidate:
        candidate["pointwise_residual"] = candidate["use_residual"]
    for key, expected in student.items():
        if key not in candidate:
            raise ValueError(f"baseline config missing {key}")
        actual = candidate[key]
        if isinstance(expected, bool) and type(actual) is not bool:
            raise ValueError(f"baseline config {key} must be boolean")
        if actual != expected:
            raise ValueError(f"baseline config {key}={actual!r}, student has {expected!r}")


def check_metric(tag):
    if tag not in (PRIMARY, METRIC_DEFINITION):
        raise ValueError("baseline metric must be validation NDCG@5 excluding all-zero queries")


def score(value):
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError("baseline validation NDCG@5 outside [0, 1]")
    return result


def native_trials(path, student, seeds):
    scores = {}
    errors = []
    for file in path.glob("trials/*/results/runs/*/result.json"):
        try:
            obj = read_json(file)
            cfg = obj["config"]
            seed = cfg["seed"]
            if type(seed) is not int or seed not in seeds:
                continue
            if obj.get("status", "completed") != "completed":
                continue
            if any(cfg.get(key) != student[key] for key in
                   ("num_dnn_layers", "hidden_layer_size", "noise_sigma")):
                continue
            if cfg.get("pointwise_residual", cfg.get("use_residual")) != student["pointwise_residual"]:
                continue
            check_config(cfg, student)
            check_metric(obj.get("selection_metric"))
            value = score(obj["validation"][PRIMARY])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
            continue
        if seed in scores and scores[seed] != value:
            raise ValueError(f"conflicting native baseline trials for seed {seed}")
        scores[seed] = value
    if set(scores) != set(seeds) and errors:
        raise ValueError(errors[0])
    return scores


def small_file(path, student):
    if path.suffix.lower() == ".csv":
        obj = read_json(path.with_suffix(".config.json"))
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        obj["per_seed"] = rows
    else:
        obj = read_json(path)
    check_config(obj["config"], student)
    check_metric(obj.get("selection_metric", obj.get("metric")))
    scores = {}
    for row in obj["per_seed"]:
        seed = row["seed"]
        if type(seed) is not int and not (isinstance(seed, str) and seed.isdecimal()):
            raise ValueError(f"invalid baseline seed {seed!r}")
        seed = int(seed)
        if seed in scores:
            raise ValueError(f"duplicate baseline seed {seed}")
        scores[seed] = score(row[PRIMARY])
    return scores


def load_baseline(path, student, seeds):
    if path is None:
        return None, "No baseline results supplied."
    try:
        if (path.is_file() and path.name in ("comparison.json", "per_seed_comparison.csv")
                and (path.parent / "trials").is_dir()):
            path = path.parent
        if path.is_dir():
            scores = native_trials(path, student, seeds)
        else:
            scores = small_file(path, student)
        missing = set(seeds) - scores.keys()
        if missing:
            raise ValueError(f"missing compatible baseline scores for seeds {sorted(missing)}")
        return {seed: scores[seed] for seed in seeds}, None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"Baseline unavailable ({exc})."
