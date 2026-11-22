
import numpy as np
import pytest
import torch
from torch import nn

import analyze_results
import data
import run_experiments as launcher
import train
from config import HERE, PRIMARY, load_config, make_student, read_json
from data import QueryDataset
from evaluate import evaluate
from losses import combined_loss, kd_loss, ranking_loss
from model import DASALC
from teacher import GlobalPercentiles

torch.set_num_threads(1)


def test_residual_architecture_count_mask_and_gradients(tmp_path):
    cfg = load_config(HERE / "student_config.json")
    student = make_student(cfg)
    pure = make_student(dict(cfg, pointwise_residual=False))
    assert isinstance(student.dnn_blocks[0].shortcut, nn.Linear)
    assert all(isinstance(block.shortcut, nn.Identity) for block in student.dnn_blocks[1:])
    assert len(student.dnn_blocks) == 4
    assert sum(p.numel() for p in student.parameters()) - sum(
        p.numel() for p in pure.parameters()) == (136 + 1) * 512
    changed = dict(cfg, num_dnn_layers=3, hidden_layer_size=16, use_log1p=False,
                   attention_head_size=4, use_input_bn=False, cross_mode="concat")
    from config import atomic_json
    path = tmp_path / "student.json"
    atomic_json(path, changed)
    model = make_student(load_config(path))
    assert len(model.dnn_blocks) == 3
    assert model.h_out.out_features == 16
    assert model.input_bn is None and not model.use_log1p and model.concat_context
    x = torch.randn(2, 5, 136)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
    for model in (student, pure, model):
        pred = model(x, mask)
        assert pred.shape == mask.shape
        assert torch.equal(pred[~mask], torch.zeros(3))
        pred.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_kd_masks_scaling_and_group_reductions(temperature):
    student = torch.tensor([[1., -1., 100.], [0., 2., 0.], [4., -7., 0.], [1., 2., 3.]],
                           requires_grad=True)
    teacher = torch.tensor([[2., 1., -100.], [1., 0., 1.], [9., 10., 0.], [3., 2., 1.]],
                           requires_grad=True)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    labels = torch.tensor([[1, 0, 999], [0, 3, 1], [0, 0, 999], [5, 4, 3]])
    rank_expected = sum(
        -(labels[i, mask[i]] * student[i, mask[i]].log_softmax(0)).sum()
        for i in range(2)
    ) / 5
    kd_expected = sum(
        torch.nn.functional.kl_div((student[i, mask[i]] / temperature).log_softmax(0),
                                   (teacher[i, mask[i]] / temperature).softmax(0), reduction="sum")
        for i in range(2)
    ) / 2
    total, rank, raw, scaled = combined_loss(student, teacher, labels, mask, 0.2, temperature)
    torch.testing.assert_close(rank, rank_expected)
    torch.testing.assert_close(raw, kd_expected)
    torch.testing.assert_close(scaled, temperature**2 * kd_expected)
    torch.testing.assert_close(total, 0.8 * rank_expected + 0.2 * temperature**2 * kd_expected)
    total.backward()
    assert teacher.grad is None
    assert torch.isfinite(student.grad).all()
    assert torch.equal(student.grad[2:], torch.zeros(2, 3))
    assert student.grad[0, 2] == 0
    assert kd_loss(student, teacher, labels * 0, mask, temperature) == 0
    assert ranking_loss(student, labels * 0, mask) == 0


def test_cpu_smoke_preflight_training_selection_and_resume(tmp_path, monkeypatch):
    for module in (launcher, train, analyze_results):
        monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr(train, "isolated_device", lambda: torch.device("cpu"))
    torch.manual_seed(0)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(9, 136)).astype(np.float32)
    y = np.tile([0, 1, 3], 3).astype(np.float32)
    qid = np.repeat([1, 2, 3], 3)
    for split in ("train", "vali", "test"):
        folder = tmp_path / "dataset" / "web30k" / "Fold1"
        folder.mkdir(parents=True, exist_ok=True)
        lines = []
        for features, label, query in zip(x, y, qid):
            row = " ".join(f"{i}:{v:.9g}" for i, v in enumerate(features, 1))
            lines.append(f"{int(label)} qid:{query} {row}")
        (folder / f"{split}.txt").write_text("\n".join(lines) + "\n")
    model_cfg = dict(num_features=272, num_dnn_layers=1, hidden_layer_size=8,
                     num_attention_layers=1, num_attention_heads=1, attention_head_size=4,
                     use_log1p=False)
    teacher = DASALC(**model_cfg).eval()
    teacher_pt = tmp_path / "teacher.pt"
    torch.save({"config": model_cfg, "model": teacher.state_dict()}, teacher_pt)
    expected = evaluate(teacher, QueryDataset(x, y, qid), torch.device("cpu"), 64,
                        teacher_transform=GlobalPercentiles(x, "right"))[PRIMARY]
    args = launcher.build_parser().parse_args([
        "--teacher-checkpoint", str(teacher_pt), "--data-dir", str(tmp_path / "dataset"),
        "--expected-teacher-val-ndcg5", str(expected), "--verify-tol", "0.000001",
        "--alpha", "0.1", "--temperature", "1", "2", "--seeds", "0",
    ])
    cfg = dict(load_config(HERE / "student_config.json"), hidden_layer_size=8,
               num_dnn_layers=1, num_attention_layers=1, num_attention_heads=1,
               attention_head_size=4, train_list_size=2, max_steps=1, batch_size=2)
    seen = []
    prepare = data.prepare_split

    def check_split(data_dir, cache, split):
        if split == "test":
            assert (tmp_path / "results" / "selection.json").is_file()
            assert sum(p.name == "result.json" for p in tmp_path.rglob("result.json")) == 2
        seen.append(split)
        return prepare(data_dir, cache, split)

    def cpu_queue(specs, gpus, train_path, vali_path, scores, args, fd, key):
        assert seen == ["train", "vali"]
        assert read_json(tmp_path / "results" / "teacher_preflight.json")["status"] == "verified"
        assert len(specs) == 2
        out = [train.train(s, train_path, vali_path, scores, torch.device("cpu"), 0) for s in specs]
        for spec, obj in zip(specs, out):
            assert train.completed(spec) == obj
        damaged = train.checkpoint_path(specs[-1]["id"])
        damaged.write_bytes(b"interrupt")
        assert train.completed(specs[-1]) is None
        assert train.completed(specs[0]) == out[0]
        repaired = train.train(specs[-1], train_path, vali_path, scores, torch.device("cpu"), 0)
        assert train.completed(specs[-1]) == repaired
        return [out[0], repaired]

    monkeypatch.setattr(data, "prepare_split", check_split)
    monkeypatch.setattr(launcher, "run_queue", cpu_queue)
    launcher.run_locked(args, cfg, ["0"], -1)
    assert seen == ["train", "vali", "test"]
    assert len(list(tmp_path.rglob("test.json"))) == 1
    report = read_json(tmp_path / "results" / "summary.json")
    assert len(report["ranking"]) == 2 and report["baseline"]["unavailable"]
    assert (tmp_path / "results" / "paired_improvement.png").is_file()

    seen.clear()
    args.validate_only = True
    args.expected_teacher_val_ndcg5 = 0.1
    with pytest.raises(RuntimeError, match="validation mismatch"):
        launcher.run_locked(args, cfg, ["0"], -1)
    assert seen == ["train", "vali"]
