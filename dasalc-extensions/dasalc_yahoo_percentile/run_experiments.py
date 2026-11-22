"""Run the Yahoo Set 1 percentile experiments and an optional log-only baseline."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import fcntl
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from analyze_results import compare, completed_results
from common import MODES, NAMES, PRIMARY, RESULTS, ROOT, RUN_MODES, read_json, training_config, write_json
from data import CACHE_VERSION, SPLIT_FILES, QueryDataset, data_sources, make_loader, prepare_split, source_id
from evaluate import evaluate
from features import RAW_FEATURES
from train import load_checkpoint, setup_run, train

DEFAULT_DATA = ROOT.parents[1] / "data" / "yahoo"


class Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, message):
        self.terminal.write(message)
        return self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


@contextmanager
def run_log(directory):
    with (directory / "train.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            try:
                yield
            except Exception:
                traceback.print_exc()
                raise


def config_for(mode, settings, sources):
    width = RAW_FEATURES if mode == "baseline" else 2 * RAW_FEATURES
    return {**settings, "experiment": NAMES[mode], "set": 1,
            "num_features": width, "cross_mode": "latent_cross",
            "feature_cache_version": CACHE_VERSION, "cuda_tf32": True, "sources": sources}


def resolve_device(value):
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Choose auto, cpu or a visible CUDA device such as cuda:0.")
    if device.type == "cuda" and (not torch.cuda.is_available() or
                                 (device.index is not None and device.index >= torch.cuda.device_count())):
        raise ValueError(f"CUDA device {device} is unavailable.")
    return device


def score_test(mode, result, train_source, test_source, device):
    directory = RESULTS / mode
    if result["test"] is not None:
        if result["test_source"] != test_source:
            raise ValueError("Test source changed since the saved evaluation.")
        return

    with run_log(directory):
        test_cache = prepare_split("test", test_source, train_source, [mode])[mode]
        setup_run(result["config"]["seed"])
        model = load_checkpoint(directory, device)
        loader = make_loader(QueryDataset(test_cache), result["config"]["eval_batch_size"], device)
        started = time.perf_counter()
        result["test"] = evaluate(model, loader, device)
        result["test_source"] = test_source
        result["test_seconds"] = time.perf_counter() - started
        result["test_device"] = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
        write_json(directory / "result.json", result)
        print(f"[test] {mode}: {result['test']}", flush=True)


def train_mode(mode, config, train_cache, validation_cache, device):
    directory = RESULTS / mode
    directory.mkdir(exist_ok=True)
    with run_log(directory):
        if device.type == "cuda":
            torch.cuda.set_device(device)
        print(f"[launcher] Training {NAMES[mode]} on {device}", flush=True)
        return train(config, train_cache, validation_cache, directory, device)


def run(data_dir, modes, devices, parallel):
    sources = data_sources(data_dir)
    test_source = source_id(data_dir / SPLIT_FILES["test"])
    settings = training_config()
    configs = {mode: config_for(mode, settings, sources) for mode in RUN_MODES}
    results = completed_results()
    for mode, result in results.items():
        directory = RESULTS / mode
        if (result["config"] != configs[mode] or read_json(directory / "config.json") != configs[mode]
                or not (directory / "best.pt").is_file()):
            raise ValueError(f"Saved {mode} result does not match this dataset/configuration or lacks its checkpoint.")

    # Completed runs need only their saved metrics and checkpoint.
    prepared_modes = tuple(mode for mode in modes if mode not in results)
    caches = {split: prepare_split(split, sources[split], sources["train"], prepared_modes)
              for split in ("train", "vali")}

    pending = {}
    for mode in modes:
        if mode in results:
            print(f"[launcher] Reusing completed {mode} run.")
        else:
            pending[mode] = (mode, configs[mode], caches["train"][mode], caches["vali"][mode], devices[mode])

    if parallel and len(pending) > 1:
        with ProcessPoolExecutor(max_workers=len(pending), mp_context=get_context("spawn")) as pool:
            futures = {pool.submit(train_mode, *job): mode for mode, job in pending.items()}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                compare(results)
    else:
        for mode, job in pending.items():
            results[mode] = train_mode(*job)
            compare(results)

    if all(mode in results for mode in MODES):
        winner = max(MODES, key=lambda mode: results[mode]["validation"][PRIMARY])
        print(f"[selection] {winner} by validation NDCG@5 {results[winner]['validation'][PRIMARY]:.6f}")
        score_test(winner, results[winner], sources["train"], test_source, devices[winner])
    if "baseline" in results:
        score_test("baseline", results["baseline"], sources["train"], test_source, devices["baseline"])
    print(compare(results), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("YAHOO_SET1", DEFAULT_DATA)),
                        help="Directory containing set1.train.txt, set1.valid.txt and set1.test.txt")
    parser.add_argument("--experiment", choices=(*RUN_MODES, "both"), default="both")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--device", default="auto", help="auto, cpu, or a visible cuda:N")
    placement.add_argument("--parallel", action="store_true",
                           help="Train global on cuda:0 and query on cuda:1 concurrently")
    args = parser.parse_args()
    missing = [name for name in SPLIT_FILES.values() if not (args.data_dir / name).is_file()]
    if missing:
        parser.error(f"Missing under {args.data_dir}: {', '.join(missing)}. Use --data-dir YAHOO_DIR.")
    if args.parallel and args.experiment != "both":
        parser.error("--parallel requires --experiment both.")
    try:
        if args.parallel:
            devices = {mode: resolve_device(f"cuda:{index}") for index, mode in enumerate(MODES)}
            devices["baseline"] = devices["global"]
        else:
            device = resolve_device(args.device)
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda:0")
            devices = dict.fromkeys(RUN_MODES, device)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))

    modes = MODES if args.experiment == "both" else (args.experiment,)
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / ".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another launcher is using this project directory.")
        run(args.data_dir, modes, devices, args.parallel)


if __name__ == "__main__":
    main()
