import json
import time

import pytest

from baseline import load_baseline
from config import HERE, PRIMARY, atomic_json, load_config, read_json
from gpu_utils import assigned_gpus, dispatch
from run_experiments import build_parser, make_specs


def test_default_grid_and_config_fingerprint():
    args = build_parser().parse_args([])
    cfg = load_config(args.student_config)
    items = make_specs(cfg, args.alpha, args.temperature, args.seeds, "synthetic")
    assert len({item["id"] for item in items}) == 8
    assert {(s["alpha"], s["temperature"], s["seed"]) for s in items} == {
        (a, t, seed) for a in (0.1, 0.2) for t in (1.0, 2.0) for seed in (0, 1)
    }
    assert cfg["pointwise_residual"] is True
    changed = dict(cfg, hidden_layer_size=32)
    assert make_specs(changed, [0.1], [1.0], [0], "synthetic")[0]["id"] != items[0]["id"]
    with pytest.raises(ValueError):
        make_specs(cfg, [0], [1.0], [0], "synthetic")


def test_gpu_resolution(tmp_path):
    assert assigned_gpus({"CUDA_VISIBLE_DEVICES": "3,GPU-abc"}) == (["3", "GPU-abc"], False)
    assert assigned_gpus({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "2,7"}) == (["2", "7"], True)
    assert assigned_gpus({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "2,7",
                          "CUDA_VISIBLE_DEVICES": "0,1"}) == (["0", "1"], False)
    with pytest.raises(ValueError):
        assigned_gpus({"SLURM_JOB_ID": "1", "SLURM_GPUS_ON_NODE": "1",
                       "CUDA_VISIBLE_DEVICES": "0,1"})
    with pytest.raises(RuntimeError):
        assigned_gpus({"SLURM_JOB_ID": "1", "SLURM_GPUS_ON_NODE": "4"})
    with pytest.raises(ValueError):
        assigned_gpus({"CUDA_VISIBLE_DEVICES": ""})
    with pytest.raises(ValueError, match="conflicts"):
        assigned_gpus({"SLURM_JOB_ID": "1", "SLURM_JOB_GPUS": "2,7",
                       "CUDA_VISIBLE_DEVICES": "5,6"})
    gpu_file = tmp_path / "gpu"
    gpu_file.write_text("nodeA-gpu4\nnodeB-gpu6\nnodeA.example-gpu1\n")
    assert assigned_gpus({"PBS_JOBID": "1", "PBS_GPUFILE": str(gpu_file)}, "nodeA") == (
        ["4", "1"], True
    )


@pytest.mark.parametrize("gpus", [["0"], ["2", "7", "9"]])
def test_dynamic_dispatch_and_retry(gpus):
    active = set()
    launched = []
    finished = []
    max_parallel = 0

    class Child:
        def __init__(self, task, gpu, code):
            self.task, self.gpu, self.code = task, gpu, code
            self.done = time.monotonic() + (0.04 if task == 0 else 0.001)

        def poll(self):
            if time.monotonic() < self.done:
                return None
            active.remove(self.gpu)
            return self.code

    def start(task, gpu):
        nonlocal max_parallel
        assert gpu not in active
        active.add(gpu)
        max_parallel = max(max_parallel, len(active))
        code = int(task == 1 and task not in launched)
        launched.append(task)
        return Child(task, gpu, code)

    def finish(task, code):
        if code == 0:
            finished.append(task)
        return code == 0

    assert dispatch(range(6), gpus, start, finish, retries=1, poll_interval=0.001) == []
    assert launched.count(1) == 2
    assert sorted(finished) == list(range(6))
    assert max_parallel == len(gpus)
    if len(gpus) > 1:
        assert finished.index(2) < finished.index(0)


def test_native_json_csv_baseline(tmp_path):
    cfg = load_config(HERE / "student_config.json")
    scores = {0: 0.51, 1: 0.49}
    for seed, value in scores.items():
        loc = tmp_path / f"trials/residual_seed{seed}/results/runs/residual/result.json"
        atomic_json(loc, {"config": dict(cfg, seed=seed), "validation": {PRIMARY: value},
                          "selection_metric": PRIMARY})
    assert load_baseline(tmp_path, cfg, [0, 1]) == (scores, None)
    assert load_baseline(tmp_path, dict(cfg, learning_rate=0.002), [0, 1])[0] is None
    rows = [{"seed": seed, PRIMARY: value} for seed, value in scores.items()]
    header = {"config": cfg, "selection_metric": PRIMARY}
    small = tmp_path / "baseline.json"
    small.write_text(json.dumps(dict(header, per_seed=rows)))
    assert load_baseline(small, cfg, [1]) == ({1: 0.49}, None)
    atomic_json(tmp_path / "baseline.config.json", header)
    csv = tmp_path / "baseline.csv"
    csv.write_text(f"seed,{PRIMARY}\n0,0.51\n1,0.49\n")
    assert load_baseline(csv, cfg, [0, 1]) == (scores, None)
    assert load_baseline(csv, cfg, [0, 2])[0] is None
    atomic_json(tmp_path / "baseline.config.json", dict(header, selection_metric="ndcg@5"))
    assert load_baseline(csv, cfg, [0, 1])[0] is None


def test_actual_queue_skips_completed_and_sets_worker_masks(tmp_path, monkeypatch):
    import run_experiments as launcher
    import train

    monkeypatch.setattr(launcher, "HERE", tmp_path)
    cfg = load_config(HERE / "student_config.json")
    specs = make_specs(cfg, [0.1], [1.0, 2.0], [0, 1], "synthetic")
    saved = {specs[0]["id"]: {"validation": {PRIMARY: 0.5}}}
    monkeypatch.setattr(train, "completed", lambda spec: saved.get(spec["id"]))
    masks = []

    class Child:
        pid = 42

        def __init__(self, rid):
            self.rid = rid

        def poll(self):
            saved[self.rid] = {"validation": {PRIMARY: 0.5}}
            return 0

    def launch(command, **kwargs):
        spec = read_json(command[3])
        assert spec["id"] != specs[0]["id"]
        assert kwargs["pass_fds"] == (23,)
        masks.append(kwargs["env"]["CUDA_VISIBLE_DEVICES"])
        return Child(spec["id"])

    monkeypatch.setattr(launcher.subprocess, "Popen", launch)
    args = launcher.build_parser().parse_args([])
    result = launcher.run_queue(specs, ["3", "7"], "train", "vali", "scores", args, 23, "grid")
    assert len(result) == 4
    assert masks == ["3", "7", "3"]
    status = json.loads((tmp_path / "results" / "progress.json").read_text())
    assert len(status["completed"]) == 4 and not status["last_attempt_failed"]
