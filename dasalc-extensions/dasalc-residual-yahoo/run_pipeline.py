#!/usr/bin/env python3
"""Yahoo Set 1 DASALC: 20 x seed0 -> top 5 x seeds1-3 -> 4 paired ablations.

Run directly from ltr/dasalc-extensions/dasalc-residual-yahoo/. PBS/Slurm support
one independent training subprocess per allocated CUDA GPU. Test is touched
ONLY after the validation-selected winner and four paired training runs exist.
"""
from __future__ import annotations

import argparse
import csv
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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

ROOT = Path(__file__).resolve().parent
LTR_ROOT = ROOT.parent.parent
LAYERS = (2, 3, 4, 5, 6)
HIDDEN = (512, 1024)
SIGMAS = (0.5, 1.0)
SEEDS = (0, 1, 2, 3)
PRIMARY_METRIC = 'ndcg@5_excl_invalid'


@dataclass(frozen=True)
class Trial:
    layers: int
    hidden: int
    sigma: float
    seed: int
    residual: bool = True

    @property
    def name(self) -> str:
        mode = 'residual' if self.residual else 'nonresidual'
        return f'{mode}_L{self.layers}_H{self.hidden}_sigma{self.sigma:.1f}_seed{self.seed}'

    @property
    def config_id(self) -> str:
        return f'L{self.layers}_H{self.hidden}_sigma{self.sigma:.1f}'

    def describe(self) -> dict:
        return {'layers': self.layers, 'hidden': self.hidden,
                'sigma': self.sigma, 'seed': self.seed,
                'residual': self.residual}


def grid(seed: int = 0) -> list[Trial]:
    return [Trial(l, h, s, seed) for l in LAYERS for h in HIDDEN for s in SIGMAS]


def get_train_config(t: Trial, args):
    # TrainConfig and the model are the same as the original residual project,
    # with only Yahoo data/700 features and seed-aware run IDs changed.
    from train import TrainConfig
    return TrainConfig(num_dnn_layers=t.layers, hidden_layer_size=t.hidden,
                       noise_sigma=t.sigma, seed=t.seed,
                       pointwise_residual=t.residual,
                       learning_rate=args.learning_rate,
                       max_steps=args.max_steps, patience=args.patience)


def trial_dir(t: Trial, args) -> Path:
    return args.output_root / 'results' / 'trials' / t.name


def checkpoint_file(t: Trial, args) -> Path:
    return args.output_root / 'checkpoints' / t.name / 'best.pt'


def result_file(t: Trial, args) -> Path:
    return trial_dir(t, args) / 'result.json'


def write_json(path: Path, obj) -> None:
    from io_utils import atomic_json_dump
    atomic_json_dump(obj, path)


def load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_completed(t: Trial, args):
    path = result_file(t, args)
    if not path.is_file():
        return None
    result = load_json(path)
    if result.get('status') != 'completed':
        raise RuntimeError(f'{path}: expected status=completed')
    expected = asdict(get_train_config(t, args))
    if result.get('config') != expected:
        raise RuntimeError(f'{path}: saved config does not match the requested settings')
    if result.get('run_id') != t.name or result.get('selection_metric') != PRIMARY_METRIC:
        raise RuntimeError(f'{path}: run ID or validation metric mismatch')
    ckpt = checkpoint_file(t, args)
    if not ckpt.is_file():
        raise RuntimeError(f'{path}: completed run has no checkpoint at {ckpt}')
    if Path(result.get('checkpoint', '')).resolve() != ckpt.resolve():
        raise RuntimeError(f'{path}: unexpected checkpoint file reference')
    value = float(result['validation'][PRIMARY_METRIC])
    if not math.isfinite(value):
        raise RuntimeError(f'{path}: non-finite validation NDCG')
    return result


def get_score(t: Trial, args) -> float:
    found = read_completed(t, args)
    if found is None:
        raise RuntimeError(f'Missing completed run: {t.name}')
    return float(found['validation'][PRIMARY_METRIC])


def make_csv(path: Path, headers: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def stats(numbers: list[float]) -> dict:
    return {'mean': statistics.mean(numbers),
            'sample_std': statistics.stdev(numbers) if len(numbers) >= 2 else 0.0,
            'min': min(numbers), 'max': max(numbers), 'n': len(numbers)}


def safe_fixed_selection(path: Path, payload) -> None:
    """Freeze top-five and winner choices against unexpected rerun changes."""
    if path.is_file():
        if load_json(path) != payload:
            raise RuntimeError(f'{path}: saved selection differs; do not alter prior '
                               'results midway through an experiment')
    else:
        write_json(path, payload)


def refresh_progress(tasks: list[Trial], args, stage: str) -> None:
    rows = []
    for t in tasks:
        if read_completed(t, args) is not None:
            state = 'completed'
        elif (trial_dir(t, args) / 'failure.json').exists():
            state = 'failed'
        else:
            state = 'pending'
        rows.append({'run_id': t.name, 'status': state})
    write_json(args.output_root / 'results' / 'progress.json',
               {'stage': stage, 'completed': sum(r['status'] == 'completed' for r in rows),
                'failed': sum(r['status'] == 'failed' for r in rows),
                'pending': sum(r['status'] == 'pending' for r in rows), 'runs': rows})


def worker_run(t: Trial, args):
    import torch
    from data import load_split
    from train import run_id, train_one_config

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError('Worker has no CUDA GPU (check scheduler allocation)')
    torch.set_num_threads(max(1, args.threads_per_gpu))
    cfg = get_train_config(t, args)
    if cfg.num_features != 700 or cfg.dataset != 'yahoo' or cfg.split_id != 'set1':
        raise RuntimeError('Yahoo Set 1 configuration integrity failure')
    if not (cfg.num_attention_layers == 4 and cfg.num_attention_heads == 4
            and cfg.attention_head_size == 128 and cfg.dnn_dropout == 0.7
            and cfg.attention_dropout == 0.7 and cfg.batch_size == 256
            and cfg.max_epochs == 400 and cfg.eval_batch_size == 64
            and cfg.train_list_size == 200 and cfg.precision == 'fp32'
            and cfg.use_input_bn and cfg.use_attention and cfg.use_log1p
            and cfg.optimizer == 'adam' and cfg.loss_reduction == 'tfr'):
        raise RuntimeError('Fixed Yahoo baseline configuration mismatch')
    if run_id(cfg) != t.name:
        raise RuntimeError(f'Run-id mismatch: {run_id(cfg)} != {t.name}')
    splits = {split: load_split(args.data_dir, split) for split in ('train', 'vali')}
    result = train_one_config(
        cfg, splits, torch.device('cuda:0'), trial_dir(t, args),
        checkpoint_file(t, args).parent,
        args.output_root / 'logs' / f'{t.name}.log',
        loader_workers=args.loader_workers,
    )
    actual = read_completed(t, args)
    if actual is None or abs(float(actual['validation'][PRIMARY_METRIC]) -
                             float(result['validation'][PRIMARY_METRIC])) > 1e-10:
        raise RuntimeError(f'Result verification failed for {t.name}')
    print(f'[worker] {t.name} NDCG@5={get_score(t, args):.6f}', flush=True)


def launch_worker(t: Trial, gpu: str, args):
    if read_completed(t, args) is not None:
        print(f'[resume] SKIP {t.name}', flush=True)
        return
    result_dir = trial_dir(t, args)
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / 'failure.json').unlink(missing_ok=True)
    cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--_worker',
           '--layers', str(t.layers), '--hidden', str(t.hidden),
           '--sigma', str(t.sigma), '--seed', str(t.seed),
           '--learning-rate', str(args.learning_rate),
           '--max-steps', str(args.max_steps), '--patience', str(args.patience),
           '--data-dir', str(args.data_dir), '--output-root', str(args.output_root),
           '--loader-workers', str(args.loader_workers),
           '--threads-per-gpu', str(args.threads_per_gpu)]
    if not t.residual:
        cmd.append('--no-residual')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    env['OMP_NUM_THREADS'] = str(args.threads_per_gpu)
    env['MKL_NUM_THREADS'] = str(args.threads_per_gpu)
    env['PYTHONUNBUFFERED'] = '1'
    log = result_dir / 'launcher.log'
    print(f'[GPU {gpu}] START {t.name}', flush=True)
    with log.open('w', encoding='utf-8') as f:
        f.write(f'GPU token: {gpu}\nCommand: {" ".join(cmd)}\n\n')
        f.flush()
        completed = subprocess.run(cmd, env=env, cwd=ROOT,
                                   stdout=f, stderr=subprocess.STDOUT, check=False)
    if completed.returncode != 0 or read_completed(t, args) is None:
        raise RuntimeError(f'{t.name} exited {completed.returncode}; see {log}')
    print(f'[GPU {gpu}] DONE {t.name} NDCG@5={get_score(t,args):.6f}', flush=True)


def run_stage(stage: str, tasks: list[Trial], gpu_tokens: list[str], args):
    pending = queue.Queue()
    failed = []
    for t in tasks:
        if read_completed(t, args) is not None:
            continue
        fail = trial_dir(t, args) / 'failure.json'
        if fail.exists() and not args.retry_failed:
            failed.append(f'{t.name} has failure.json (use --retry-failed)')
        else:
            pending.put(t)
    print(f'[{stage}] total={len(tasks)}, completed={len(tasks)-pending.qsize()-len(failed)}, '
          f'pending={pending.qsize()}, prior_failed={len(failed)}, '
          f'GPUs={len(gpu_tokens)}', flush=True)
    refresh_progress(tasks, args, stage)
    if not pending.empty():
        errors = []
        lock = threading.Lock()

        def consume(gpu):
            while True:
                try:
                    t = pending.get_nowait()
                except queue.Empty:
                    break
                try:
                    launch_worker(t, gpu, args)
                except Exception as exc:
                    error = {'run_id': t.name, 'stage': stage,
                             'message': str(exc), 'traceback': traceback.format_exc()}
                    write_json(trial_dir(t,args)/'failure.json', error)
                    with lock:
                        errors.append(error)
                    print(f'[ERROR] {t.name}: {exc}', flush=True)
                finally:
                    with lock:
                        refresh_progress(tasks, args, stage)
                    pending.task_done()

        with ThreadPoolExecutor(max_workers=min(len(gpu_tokens), pending.qsize())) as pool:
            futures = [pool.submit(consume, token) for token in
                       gpu_tokens[:min(len(gpu_tokens), pending.qsize())]]
            for future in futures:
                future.result()
        failed.extend(e['message'] for e in errors)
    if failed:
        raise RuntimeError(f'{stage}: {len(failed)} run(s) failed. '
                           f'Inspect results/trials/*/failure.json and launcher.log. '
                           f'Resubmit with --retry-failed to retry: {failed[:3]}')
    if any(read_completed(t,args) is None for t in tasks):
        raise RuntimeError(f'{stage}: incomplete results prevent model selection')
    print(f'[{stage}] all {len(tasks)} runs complete', flush=True)


def report_stage1(args):
    rows = []
    for t in grid(seed=0):
        result = read_completed(t, args)
        rows.append({'run_id': t.name, 'config': t.config_id,
                     'layers': t.layers, 'hidden': t.hidden, 'sigma': t.sigma,
                     'seed': t.seed, 'val_ndcg5': get_score(t, args),
                     'parameters': result['num_parameters'],
                     'best_step': result['best_step'],
                     'duration_seconds': result['duration_seconds']})
    rows.sort(key=lambda r: (-r['val_ndcg5'], r['config']))
    for i, row in enumerate(rows, start=1):
        row['rank'] = i
    results = args.output_root / 'results'
    write_json(results/'stage1_all20.json', rows)
    make_csv(results/'stage1_all20.csv',
             ['rank','config','layers','hidden','sigma','seed','val_ndcg5',
              'parameters','best_step','duration_seconds','run_id'], rows)
    top5 = [{'config': row['config'], 'layers': row['layers'],
             'hidden': row['hidden'], 'sigma': row['sigma']}
            for row in rows[:5]]
    safe_fixed_selection(results/'selected_top5.json', top5)
    print('\n=== STAGE 1: TOP FIVE (single seed) ===', flush=True)
    for i, r in enumerate(rows[:5],1):
        print(f'{i}. {r["run_id"]} : {r["val_ndcg5"]:.6f}', flush=True)
    return top5


def report_stage2(top5, args):
    ranked = []
    for entry in top5:
        trials = [Trial(entry['layers'],entry['hidden'],entry['sigma'],s)
                  for s in SEEDS]
        values = [get_score(t,args) for t in trials]
        ranked.append({**entry, 'parameters': read_completed(trials[0],args)['num_parameters'],
                       'mean_ndcg5': statistics.mean(values),
                       'sample_std': statistics.stdev(values),
                       'by_seed': {str(s):v for s,v in zip(SEEDS,values)},
                       'scores': values})
    ranked.sort(key=lambda r: (-r['mean_ndcg5'],r['sample_std'],r['config']))
    for idx, r in enumerate(ranked,1):
        r['rank'] = idx
    results = args.output_root / 'results'
    write_json(results/'top5_four_seed.json',ranked)
    csv_rows = [{**r, **{f'seed{s}':r['by_seed'][str(s)] for s in SEEDS}}
                for r in ranked]
    make_csv(results/'top5_four_seed.csv',
             ['rank','config','layers','hidden','sigma','parameters',
              'mean_ndcg5','sample_std',*[f'seed{s}' for s in SEEDS]], csv_rows)
    winner = {key:ranked[0][key] for key in ('config','layers','hidden','sigma')}
    safe_fixed_selection(results/'selected_winner.json',winner)
    print('\n=== STAGE 2: FOUR-SEED RESIDUAL RANKING ===',flush=True)
    for r in ranked:
        print(f'{r["rank"]}. {r["config"]}: '
              f'{r["mean_ndcg5"]:.6f} ± {r["sample_std"]:.6f}',flush=True)
    return winner


def paired_report(winner, args, kind: str, values_r: list[float], values_n: list[float]):
    deltas = [r - n for r,n in zip(values_r,values_n)]
    rows = [{'seed':s,'residual':r,'nonresidual':n,'delta':d}
            for s,r,n,d in zip(SEEDS, values_r,values_n,deltas)]
    result = {'dataset':'yahoo_set1', 'metric': f'{kind}_{PRIMARY_METRIC}',
              'selected_config':winner, 'residual':stats(values_r),
              'nonresidual':stats(values_n), 'paired_gain':stats(deltas),
              'relative_gain_pct': 100*statistics.mean(deltas)/statistics.mean(values_n)
                                   if statistics.mean(values_n) != 0 else None,
              'by_seed':rows}
    results = args.output_root/'results'
    write_json(results/f'{kind}_comparison.json',result)
    make_csv(results/f'{kind}_paired_seeds.csv',
             ['seed','residual','nonresidual','delta'], rows)
    return result


def validation_comparison(winner, args):
    res = [Trial(winner['layers'],winner['hidden'],winner['sigma'],s,True)
           for s in SEEDS]
    nres = [Trial(winner['layers'],winner['hidden'],winner['sigma'],s,False)
            for s in SEEDS]
    return paired_report(winner,args,'validation',
                         [get_score(t,args) for t in res],
                         [get_score(t,args) for t in nres])


def evaluate_heldout(t: Trial, test_data, device, args):
    from data import QueryDataset, make_loader
    from evaluate import evaluate
    from train import build_model, count_parameters
    import torch

    dest = args.output_root/'results'/'test_runs'/f'{t.name}.json'
    if dest.is_file():
        previous = load_json(dest)
        if previous.get('run_id') != t.name or previous.get('checkpoint') != str(checkpoint_file(t,args).resolve()):
            raise RuntimeError(f'Unexpected saved test evaluation at {dest}')
        return previous
    cfg = get_train_config(t,args)
    result = read_completed(t,args)
    model = build_model(cfg).to(device)
    if count_parameters(model) != result['num_parameters']:
        raise RuntimeError(f'Parameter count mismatch for {t.name}')
    ckpt = torch.load(checkpoint_file(t,args),map_location=device,weights_only=False)
    if ckpt['config'] != asdict(cfg):
        raise RuntimeError(f'Checkpoint config mismatch for {t.name}')
    model.load_state_dict(ckpt['model_state_dict'])
    dataset = QueryDataset(*test_data)
    loader = make_loader(dataset,batch_size=cfg.eval_batch_size,shuffle=False,
                         num_workers=0,pin_memory=device.type=='cuda')
    metrics = evaluate(model,loader,device)
    report = {'run_id':t.name,'checkpoint':str(checkpoint_file(t,args).resolve()),
              'configuration':asdict(cfg),'test':metrics}
    write_json(dest,report)
    print(f'[test] {t.name}: NDCG@5_excl_invalid='
          f'{metrics[PRIMARY_METRIC]:.6f}',flush=True)
    del model, loader, dataset
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return report


def test_worker(winner, args):
    """Evaluate the eight selected checkpoints in a GPU-isolated subprocess."""
    import torch
    from data import load_split

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError('Final evaluation worker cannot access its allocated GPU')
    device = torch.device('cuda:0')
    test_data = load_split(args.data_dir,'test')
    runs = [Trial(winner['layers'],winner['hidden'],winner['sigma'],s,res)
            for res in (True,False) for s in SEEDS]
    evaluations = {t.name:evaluate_heldout(t,test_data,device,args) for t in runs}
    rv = [evaluations[Trial(winner['layers'],winner['hidden'],winner['sigma'],s,True).name]
          ['test'][PRIMARY_METRIC] for s in SEEDS]
    nv = [evaluations[Trial(winner['layers'],winner['hidden'],winner['sigma'],s,False).name]
          ['test'][PRIMARY_METRIC] for s in SEEDS]
    paired_report(winner,args,'test',rv,nv)


def test_comparison(winner, args, gpu: str):
    # Runs after stage 3. The child sees only the allocated GPU token and has
    # its own cuda:0, regardless of parent CUDA/PBS device-number mappings.
    cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--_test_worker',
           '--learning-rate', str(args.learning_rate),
           '--max-steps', str(args.max_steps), '--patience', str(args.patience),
           '--data-dir', str(args.data_dir), '--output-root', str(args.output_root),
           '--threads-per-gpu', str(args.threads_per_gpu)]
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    env['OMP_NUM_THREADS'] = str(args.threads_per_gpu)
    env['MKL_NUM_THREADS'] = str(args.threads_per_gpu)
    log = args.output_root/'logs'/'test_evaluation.worker.log'
    print(f'[test] evaluating 8 selected checkpoints on allocated GPU {gpu}', flush=True)
    with log.open('w',encoding='utf-8') as f:
        f.write(f'GPU token: {gpu}\nCommand: {" ".join(cmd)}\n\n')
        f.flush()
        done = subprocess.run(cmd,env=env,cwd=ROOT,stdout=f,
                              stderr=subprocess.STDOUT,check=False)
    if done.returncode != 0:
        raise RuntimeError(f'Held-out test worker failed (exit {done.returncode}); see {log}')
    outfile = args.output_root/'results'/'test_comparison.json'
    if not outfile.is_file():
        raise RuntimeError(f'Test worker finished but failed to write {outfile}')
    return load_json(outfile)


def write_final_summary(winner, validation, test, args):
    result = args.output_root/'results'
    lines = ['# DASALC residual ablation on Yahoo Set 1', '',
             '**Selection:** 20 residual configs with seed 0, top five with '
             'seeds 0–3; winner by mean validation NDCG@5 excluding '
             'all-zero-relevance queries. The matched non-residual model '
             'uses the same four seeds.', '',
             f'**Selected configuration:** `{winner["config"]}`', '',
             f'Adam LR={args.learning_rate}, max_steps={args.max_steps}, '
             f'patience={args.patience}, other hyperparameters unchanged.', '']
    for title,report in [('Validation',validation),('Held-out test',test)]:
        if report is None:
            continue
        lines += [f'## {title} (NDCG@5, invalid queries excluded)', '',
                  '| Seed | Residual | Non-residual | Delta (res − nonres) |',
                  '|---:|---:|---:|---:|']
        for r in report['by_seed']:
            lines.append(f'| {r["seed"]} | {r["residual"]:.6f} | '
                         f'{r["nonresidual"]:.6f} | {r["delta"]:+.6f} |')
        lines += ['',f'**Residual:** {report["residual"]["mean"]:.6f} '
                  f'± {report["residual"]["sample_std"]:.6f} (sample SD)',
                  f'**Non-residual:** {report["nonresidual"]["mean"]:.6f} '
                  f'± {report["nonresidual"]["sample_std"]:.6f} (sample SD)',
                  f'**Paired gain:** {report["paired_gain"]["mean"]:+.6f} '
                  f'± {report["paired_gain"]["sample_std"]:.6f} (sample SD)',
                  f'**Relative gain:** {report["relative_gain_pct"]:+.3f}%'
                  if report['relative_gain_pct'] is not None else '**Relative gain:** undefined (non-residual mean = 0)', '']
    lines += ['## Interpretation', '',
              'This is a *matched-seed architecture ablation*, not a claim of '
              'statistical significance from only four seeds. The residual '
              'model includes a learned input-projection shortcut and thus '
              'has a different parameter count from the non-residual model. '
              'Selection uses validation data only; the test set is opened '
              'after selection and training are complete.', '']
    (result/'comparison.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(result/'final_summary.json',
               {'winner':winner,'validation':validation,'test':test,
                'training':{'learning_rate':args.learning_rate,
                            'max_steps':args.max_steps,'patience':args.patience,
                            'seeds':list(SEEDS)}})
    print('\n=== YAHOO FINAL MATCHED ABLATION ===',flush=True)
    print(f'Winner: {winner["config"]}',flush=True)
    print(f'Validation paired gain: {validation["paired_gain"]["mean"]:+.6f}',flush=True)
    if test:
        print(f'Held-out test paired gain: {test["paired_gain"]["mean"]:+.6f}',flush=True)
    print('Full report:',result/'comparison.md',flush=True)


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=LTR_ROOT/'data')
    p.add_argument('--output-root',type=Path,default=ROOT/'outputs/yahoo_heads4_dim128_dropout07_batch256_v2')
    p.add_argument('--learning-rate',type=float,default=0.001)
    p.add_argument('--max-steps',type=int,default=20000)
    p.add_argument('--patience',type=int,default=20)
    p.add_argument('--loader-workers',type=int,default=2)
    p.add_argument('--threads-per-gpu',type=int,default=2)
    p.add_argument('--gpu-ids',default='',help='Optional explicit allocation-owned GPU tokens')
    p.add_argument('--retry-failed',action='store_true',help='Retry failed configurations')
    p.add_argument('--skip-test',action='store_true',help='Stop after validation comparison')
    p.add_argument('--dry-run',action='store_true',help='Show the stage counts only')
    p.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--_test_worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--layers',type=int,default=4,help=argparse.SUPPRESS)
    p.add_argument('--hidden',type=int,default=512,help=argparse.SUPPRESS)
    p.add_argument('--sigma',type=float,default=0.5,help=argparse.SUPPRESS)
    p.add_argument('--seed',type=int,default=0,help=argparse.SUPPRESS)
    p.add_argument('--no-residual',action='store_true',help=argparse.SUPPRESS)
    return p


def main():
    parser=args_parser()
    args=parser.parse_args()
    args.output_root=args.output_root.expanduser().resolve()
    args.data_dir=args.data_dir.expanduser().resolve()
    if args.learning_rate<=0 or args.max_steps<=0 or args.patience<=0:
        parser.error('learning-rate, max-steps and patience must be positive')
    if args.loader_workers<0 or args.threads_per_gpu<=0:
        parser.error('loader-workers must be >=0 and threads-per-gpu must be positive')
    if args._worker:
        worker_run(Trial(args.layers,args.hidden,args.sigma,args.seed,
                         not args.no_residual),args)
        return
    if args._test_worker:
        winner_file=args.output_root/'results'/'selected_winner.json'
        if not winner_file.is_file():
            raise RuntimeError('Cannot evaluate test before winner selection')
        test_worker(load_json(winner_file),args)
        return
    if args.dry_run:
        print('Stage 1: 20 residual runs at seed 0')
        print('Stage 2: 15 additional residual runs (top five x seeds 1,2,3)')
        print('Stage 3: 4 non-residual runs (winner x seeds 0,1,2,3)')
        print('Total: 39 training runs, followed by 8 held-out test evaluations')
        return
    if not args.data_dir.is_dir():
        raise FileNotFoundError(f'Dataset directory missing: {args.data_dir}')
    results=args.output_root/'results'
    for part in (results/'trials',results/'test_runs',args.output_root/'checkpoints',
                 args.output_root/'logs'):
        part.mkdir(parents=True,exist_ok=True)
    # Persist the actual trainer configuration, rather than duplicating and
    # potentially drifting fixed hyperparameters here.
    base_config = asdict(get_train_config(Trial(2, 512, 0.5, 0), args))
    settings = {'dataset': 'yahoo_set1', 'data_dir': str(args.data_dir),
                'grid': {'layers': LAYERS, 'hidden': HIDDEN, 'sigma': SIGMAS},
                'seeds': SEEDS, 'base_config': base_config,
                'metric': PRIMARY_METRIC,
                'model_version': 'residual_yahoo_heads4_dim128_drop07_batch256_v2'}
    settings_path=results/'experiment_settings.json'
    if settings_path.is_file():
        if load_json(settings_path) != json.loads(json.dumps(settings)):
            raise RuntimeError('Training settings changed for an existing output root. '
                               'Use a new --output-root.')
    else:
        write_json(settings_path,settings)

    # Precache train/validation once to avoid concurrent parse/write races.
    from data import cache_path,load_split
    for split in ('train','vali'):
        if not cache_path(args.data_dir,split).is_file():
            print(f'[data] building {split} cache once',flush=True)
            data=load_split(args.data_dir,split)
            del data

    from gpu_allocation import allocated_gpu_tokens
    gpu_tokens=allocated_gpu_tokens(args.gpu_ids)
    run_stage('stage1_20_seed0',grid(0),gpu_tokens,args)
    top5=report_stage1(args)
    stage2=[Trial(entry['layers'],entry['hidden'],entry['sigma'],s)
            for entry in top5 for s in (1,2,3)]
    run_stage('stage2_top5_extra_seeds',stage2,gpu_tokens,args)
    winner=report_stage2(top5,args)
    stage3=[Trial(winner['layers'],winner['hidden'],winner['sigma'],s,False)
            for s in SEEDS]
    run_stage('stage3_matched_nonresidual',stage3,gpu_tokens,args)
    val=validation_comparison(winner,args)
    write_final_summary(winner,val,None,args)
    if args.skip_test:
        print('[test] skipped because --skip-test was specified',flush=True)
        return
    # Held-out test evaluation in a CUDA-isolated child on one allocated GPU.
    test=test_comparison(winner,args,gpu_tokens[0])
    write_final_summary(winner,val,test,args)


if __name__=='__main__':
    main()
