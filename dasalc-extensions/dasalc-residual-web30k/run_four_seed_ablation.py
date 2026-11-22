#!/usr/bin/env python3
"""Matched four-seed DASALC residual ablation; imports the EXISTING train.py.

Stage 1: five residual models x four shared seeds, rank by mean validation
NDCG@5 excluding all-zero-relevance queries.
Stage 2: best residual configuration without pointwise shortcuts x same seeds.
Stage 3: report means, sample SD, paired seed differences (no test leakage).

Put this file beside model.py, train.py, data.py and run_multi_gpu.py in
ltr/dasalc-extensions/dasalc-residual/. The original 20-run search is untouched.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import queue
import statistics
import subprocess
import sys
import threading
import traceback
from dataclasses import dataclass, replace

ROOT = Path(__file__).resolve().parent
LTR = ROOT.parent.parent
DEFAULT_OUT = ROOT / "results" / "four_seed_ablation_lr0.002_steps20000_pat20"
SEEDS = (0, 1, 2, 3)
TOP5 = ((4, 512, 0.5), (6, 512, 1.0), (5, 1024, 1.0),
        (4, 1024, 0.5), (6, 512, 0.5))
EXPECTED_RESIDUAL_PARAMS = {
    (4, 512, 0.5): 1585005,
    (6, 512, 1.0): 2112365,
    (5, 1024, 1.0): 5981037,
    (4, 1024, 0.5): 4929389,
    (6, 512, 0.5): 2112365,
}
METRIC = "ndcg@5_excl_invalid"


@dataclass(frozen=True)
class Trial:
    layers: int
    hidden: int
    sigma: float
    seed: int
    residual: bool = True

    @property
    def base_id(self):
        kind = "residual" if self.residual else "nonresidual"
        # IMPORTANT: match train.run_id() exactly, including sigma1.0 (not sigma1).
        return f"{kind}_L{self.layers}_H{self.hidden}_sigma{self.sigma:.1f}"

    @property
    def id(self):
        return f"{self.base_id}_seed{self.seed}"


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def trial_dir(t: Trial, a):
    return a.output_root / "trials" / t.id


def result_path(t: Trial, a):
    return trial_dir(t, a) / "results" / "runs" / t.base_id / "result.json"


def cfg_for(t: Trial, a):
    # Reuse EXACT dataclass/model defaults of the original residual experiment.
    from train import TrainConfig
    return TrainConfig(num_dnn_layers=t.layers, hidden_layer_size=t.hidden,
                       noise_sigma=t.sigma, pointwise_residual=t.residual,
                       seed=t.seed, learning_rate=a.learning_rate,
                       max_steps=a.max_steps, patience=a.patience)


def read_trial(t: Trial, a):
    path = result_path(t, a)
    if not path.exists():
        return None
    from train import run_id
    cfg = cfg_for(t, a)
    if run_id(cfg) != t.base_id:
        raise RuntimeError(f"Trainer run_id mismatch for {t.id}: {run_id(cfg)}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("status") != "completed":
        raise RuntimeError(f"Result is not complete: {path}")
    expected = vars(cfg)
    actual = result.get("config", {})
    for k, v in expected.items():
        if k not in actual:
            raise RuntimeError(f"{path}: missing config field {k}")
        if actual[k] != v:
            raise RuntimeError(f"{path}: {k}={actual[k]!r}, expected {v!r}")
    ckpt = Path(result.get("checkpoint", ""))
    if not ckpt.is_file():
        # A relative checkpoint path may have been recorded in a custom trainer.
        candidate = trial_dir(t, a) / "checkpoints" / t.base_id / "best.pt"
        if not candidate.is_file():
            raise RuntimeError(f"{path}: missing checkpoint {ckpt}")
    if result.get("selection_metric") != METRIC:
        raise RuntimeError(f"{path}: wrong selection metric")
    value = float(result["validation"][METRIC])
    if not math.isfinite(value):
        raise RuntimeError(f"{path}: non-finite validation NDCG")
    return result


def score(t: Trial, a):
    r = read_trial(t, a)
    if r is None:
        raise RuntimeError(f"Missing result: {t.id}")
    return float(r["validation"][METRIC])


def worker_main(t: Trial, a):
    # Worker is a separate process: CUDA_VISIBLE_DEVICES is set before importing
    # Torch, so this process uses only cuda:0 in its assigned GPU namespace.
    import torch
    from data import load_split
    from train import train_one_config, run_id, build_model, count_parameters
    cfg = cfg_for(t, a)
    assert run_id(cfg) == t.base_id
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("Worker has no allocated CUDA GPU")
    if t.residual:
        count = count_parameters(build_model(cfg))
        expected = EXPECTED_RESIDUAL_PARAMS[(t.layers, t.hidden, t.sigma)]
        if count != expected:
            raise RuntimeError(f"{t.id}: residual model has {count:,} params, "
                               f"expected {expected:,}. Check model.py before training.")
    base = trial_dir(t, a)
    run_dir = base / "results" / "runs" / t.base_id
    ckpt_dir = base / "checkpoints" / t.base_id
    log_path = base / "logs" / f"{t.base_id}.log"
    for path in (run_dir, ckpt_dir, log_path.parent):
        path.mkdir(parents=True, exist_ok=True)
    splits = {name: load_split(a.data_dir, name) for name in ("train", "vali")}
    result = train_one_config(cfg, splits, torch.device("cuda:0"),
                              run_dir, ckpt_dir, log_path,
                              loader_workers=a.loader_workers)
    checked = read_trial(t, a)
    if checked is None or abs(float(result["validation"][METRIC]) -
                               float(checked["validation"][METRIC])) > 1e-9:
        raise RuntimeError(f"Result verification failed: {t.id}")
    print(f"[worker] {t.id} NDCG@5={score(t,a):.6f}", flush=True)


def launch_one(t: Trial, gpu_token: str, a):
    if read_trial(t, a) is not None:
        print(f"[resume] {t.id}", flush=True)
        return
    base = trial_dir(t, a)
    base.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
           "--_worker", "--layers", str(t.layers), "--hidden", str(t.hidden),
           "--sigma", str(t.sigma), "--seed", str(t.seed),
           "--learning-rate", str(a.learning_rate), "--max-steps", str(a.max_steps),
           "--patience", str(a.patience), "--data-dir", str(a.data_dir),
           "--output-root", str(a.output_root),
           "--loader-workers", str(a.loader_workers)]
    if not t.residual:
        cmd += ["--no-residual"]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_token
    env["OMP_NUM_THREADS"] = str(a.threads_per_gpu)
    env["MKL_NUM_THREADS"] = str(a.threads_per_gpu)
    env["PYTHONUNBUFFERED"] = "1"
    log_file = base / "launcher.log"
    print(f"[GPU {gpu_token}] START {t.id}", flush=True)
    with log_file.open("w", encoding="utf-8") as f:
        f.write(f"GPU token: {gpu_token}\nCommand: {' '.join(cmd)}\n\n")
        f.flush()
        proc = subprocess.run(cmd, env=env, cwd=ROOT, stdout=f,
                              stderr=subprocess.STDOUT, check=False)
    if proc.returncode:
        raise RuntimeError(f"{t.id}: subprocess exited {proc.returncode}; see {log_file}")
    if read_trial(t, a) is None:
        raise RuntimeError(f"{t.id}: training ended without a result; see {log_file}")
    print(f"[GPU {gpu_token}] DONE {t.id} NDCG@5={score(t,a):.6f}", flush=True)


def run_stage(tasks, tokens, a, stage_label):
    pending = queue.Queue()
    for t in tasks:
        if read_trial(t, a) is None:
            pending.put(t)
    print(f"[{stage_label}] {len(tasks)} total, "
          f"{len(tasks)-pending.qsize()} complete, {pending.qsize()} pending; "
          f"{len(tokens)} GPU(s)", flush=True)
    if pending.empty():
        return
    errors = {}
    lock = threading.Lock()

    def consume(gpu):
        while True:
            try:
                t = pending.get_nowait()
            except queue.Empty:
                return
            try:
                launch_one(t, gpu, a)
            except Exception as exc:
                with lock:
                    errors[t.id] = str(exc)
                print(f"[ERROR] {t.id}: {exc}", flush=True)
            finally:
                pending.task_done()

    threads = [threading.Thread(target=consume, args=(g,))
               for g in tokens[:min(len(tokens), pending.qsize())]]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    if errors:
        atomic_json(a.output_root / f"{stage_label}_failures.json", errors)
        raise RuntimeError(f"{len(errors)} run(s) failed in {stage_label}; "
                           "inspect trials/<id>/launcher.log. Completed trials "
                           "will be skipped when the job is resubmitted.")


def summary(values):
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values)>1 else 0.0,
            "min": min(values), "max": max(values)}


def save_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def report_ranking(residual_trials, a):
    ranking = []
    for l, h, sigma in TOP5:
        seeds = [Trial(l,h,sigma,s,True) for s in a.seeds]
        scores = [score(t,a) for t in seeds]
        ranking.append({"config": seeds[0].base_id,
                        "layers": l, "hidden": h, "sigma": sigma,
                        "parameters": EXPECTED_RESIDUAL_PARAMS[(l,h,sigma)],
                        **summary(scores),
                        "by_seed": {str(seed):v for seed,v in zip(a.seeds,scores)}})
    ranking.sort(key=lambda x: (-x["mean"],x["std"],x["layers"],x["hidden"],x["sigma"]))
    for i,item in enumerate(ranking,1): item["rank"] = i
    atomic_json(a.output_root/"ranking.json", ranking)
    headings = ["rank","config","layers","hidden","sigma","parameters",
                "mean","std",*[f"seed{s}" for s in a.seeds]]
    save_csv(a.output_root/"ranking.csv",headings,
             [{**{k:r[k] for k in headings if k in r},
               **{f"seed{s}":r["by_seed"][str(s)] for s in a.seeds}}
              for r in ranking])
    print("\n=== RANKING: mean validation NDCG@5 (excl invalid) ===", flush=True)
    for r in ranking:
        print(f"{r['rank']:2}. {r['config']:<37} "
              f"{r['mean']:.6f} ± {r['std']:.6f}", flush=True)
    return ranking


def report_comparison(winner, a):
    l,h,sigma = winner["layers"], winner["hidden"], winner["sigma"]
    res = [Trial(l,h,sigma,s,True) for s in a.seeds]
    nores = [Trial(l,h,sigma,s,False) for s in a.seeds]
    rv, nv = [score(t,a) for t in res], [score(t,a) for t in nores]
    diff = [r-n for r,n in zip(rv,nv)]
    per_seed = [{"seed":s,"residual":r,"nonresidual":n,"difference":d}
                for s,r,n,d in zip(a.seeds,rv,nv,diff)]
    result = {"winner":winner["config"],"config":{"layers":l,"hidden":h,"sigma":sigma},
              "residual":summary(rv),"nonresidual":summary(nv),
              "paired_difference":summary(diff),
              "relative_gain_pct":100*statistics.mean(diff)/statistics.mean(nv),
              "training":{"lr":a.learning_rate,"max_steps":a.max_steps,
                          "patience":a.patience,"seeds":a.seeds},"per_seed":per_seed}
    atomic_json(a.output_root/"comparison.json",result)
    save_csv(a.output_root/"per_seed_comparison.csv",
             ["seed","residual","nonresidual","difference"],per_seed)
    text = ["# Matched-seed residual connection ablation", "",
            f"Winner of five residual configurations: **{winner['config']}**", "",
            "Metric: best-checkpoint validation NDCG@5 excluding all-zero queries.",
            f"Training: Adam LR {a.learning_rate}, max_steps {a.max_steps}, "
            f"patience {a.patience}; same seeds {a.seeds}.", "",
            "| Seed | Residual | Non-residual | Residual − non-residual |",
            "|---:|---:|---:|---:|"]
    for p in per_seed:
        text.append(f"| {p['seed']} | {p['residual']:.6f} | "
                    f"{p['nonresidual']:.6f} | {p['difference']:+.6f} |")
    text += ["",f"**Residual:** {result['residual']['mean']:.6f} ± "
             f"{result['residual']['std']:.6f} (sample SD)",
             f"**Non-residual:** {result['nonresidual']['mean']:.6f} ± "
             f"{result['nonresidual']['std']:.6f} (sample SD)",
             f"**Mean paired improvement:** {result['paired_difference']['mean']:+.6f}",
             f"**Relative improvement:** {result['relative_gain_pct']:+.3f}%", "",
             "**Caution:** The winning config was selected on validation data; "
             "this validation gap is not an unbiased held-out test estimate.",
             "The student architectures differ in parameter count because the "
             "first residual shortcut includes a learned projection."]
    (a.output_root/"comparison.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print("\n=== FINAL RESIDUAL VS NON-RESIDUAL ===", flush=True)
    print("Winner:", winner["config"], flush=True)
    print(f"Residual:     {result['residual']['mean']:.6f} ± "
          f"{result['residual']['std']:.6f}", flush=True)
    print(f"Non-residual: {result['nonresidual']['mean']:.6f} ± "
          f"{result['nonresidual']['std']:.6f}", flush=True)
    print(f"Paired delta: {result['paired_difference']['mean']:+.6f}", flush=True)
    print(f"Output: {a.output_root/'comparison.md'}", flush=True)


def check_architecture(a):
    # Check that supplied train.py really forwards the pointwise flag to model.py.
    import inspect
    from train import TrainConfig, build_model, count_parameters
    from model import ResidualDASALC
    if "pointwise_residual" not in inspect.signature(ResidualDASALC).parameters:
        raise RuntimeError("model.ResidualDASALC does not expose pointwise_residual; "
                           "a non-residual ablation would be invalid.")
    for l,h,sigma in TOP5:
        model = build_model(cfg_for(Trial(l,h,sigma,0,True),a))
        actual = count_parameters(model)
        expected = EXPECTED_RESIDUAL_PARAMS[(l,h,sigma)]
        del model
        if actual != expected:
            raise RuntimeError(f"Model mismatch at L{l} H{h} sigma{sigma}: "
                               f"{actual:,} params, expected {expected:,}")
    gc.collect()
    print("[preflight] model flags and all five residual parameter counts match", flush=True)


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=LTR/"data")
    p.add_argument("--output-root",type=Path,default=DEFAULT_OUT)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--learning-rate",type=float,default=0.002)
    p.add_argument("--max-steps",type=int,default=20000)
    p.add_argument("--patience",type=int,default=20)
    p.add_argument("--loader-workers",type=int,default=2)
    p.add_argument("--threads-per-gpu",type=int,default=2)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--_worker",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--layers",type=int,default=4,help=argparse.SUPPRESS)
    p.add_argument("--hidden",type=int,default=512,help=argparse.SUPPRESS)
    p.add_argument("--sigma",type=float,default=0.5,help=argparse.SUPPRESS)
    p.add_argument("--seed",type=int,default=0,help=argparse.SUPPRESS)
    p.add_argument("--no-residual",action="store_true",help=argparse.SUPPRESS)
    return p


def main():
    p=args_parser()
    a=p.parse_args()
    a.output_root=a.output_root.expanduser().resolve()
    a.data_dir=a.data_dir.expanduser().resolve()
    if len(set(a.seeds))!=len(a.seeds) or not a.seeds:
        p.error("At least one unique seed is needed")
    if a.learning_rate<=0 or a.max_steps<=0 or a.patience<=0:
        p.error("Learning rate, max_steps and patience must be positive")
    if a._worker:
        worker_main(Trial(a.layers,a.hidden,a.sigma,a.seed,not a.no_residual),a)
        return
    tasks=[Trial(l,h,sigma,s,True) for l,h,sigma in TOP5 for s in a.seeds]
    if a.dry_run:
        for t in tasks: print("RESIDUAL",t.id)
        print("Then 4 non-residual runs for the validation-selected winner.")
        return
    if not a.data_dir.is_dir():
        p.error(f"Data directory not found: {a.data_dir}")
    for name in ("train.py","model.py","data.py","run_multi_gpu.py"):
        if not (ROOT/name).exists():
            raise FileNotFoundError(f"Expected existing {ROOT/name}")
    # Do not overwrite or merge with incompatible experiments on resume.
    a.output_root.mkdir(parents=True,exist_ok=True)
    info={"seeds":a.seeds,"lr":a.learning_rate,"max_steps":a.max_steps,
          "patience":a.patience,"top_five":TOP5,"metric":METRIC,
          "max_epochs":200}
    info_path=a.output_root/"experiment_settings.json"
    if info_path.exists() and json.loads(info_path.read_text()) != json.loads(json.dumps(info)):
        raise RuntimeError(f"Settings changed since previous run: {info_path}; "
                           "use a fresh --output-root")
    atomic_json(info_path,info)
    check_architecture(a)
    # Use existing validated PBS/Slurm allocator handling. Refuse to use GPUs
    # not assigned by the scheduler when PBS exposes the whole node.
    from run_multi_gpu import visible_gpu_tokens
    tokens=visible_gpu_tokens()
    from data import cache_path,load_split
    for split in ("train","vali"):
        if not cache_path(a.data_dir,split).is_file():
            print(f"[data] creating {split} cache once",flush=True)
            data=load_split(a.data_dir,split)
            del data
            gc.collect()
    print(f"[GPUs] assigned tokens: {tokens}",flush=True)
    run_stage(tasks,tokens,a,"residual_stage")
    ranking=report_ranking(tasks,a)
    winner=ranking[0]
    other=[Trial(winner["layers"],winner["hidden"],winner["sigma"],s,False)
           for s in a.seeds]
    print(f"\n[stage 2] matched nonresidual runs for {winner['config']}",flush=True)
    run_stage(other,tokens,a,"nonresidual_stage")
    report_comparison(winner,a)


if __name__=="__main__":
    main()
