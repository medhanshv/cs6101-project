import numpy as np
import torch
from model import DASALC
from teacher import GlobalPercentiles, load_teacher, compute_train_teacher_scores
from data import QueryDataset


def test_checkpoint_loading_freezing_and_truncated_alignment(tmp_path):
    # Synthetic checkpoint ONLY; no fitting or retraining of a teacher.
    m = DASALC(num_features=272, hidden_layer_size=512,
               num_dnn_layers=2, num_attention_layers=4,
               num_attention_heads=2, attention_head_size=100,
               noise_sigma=.5, use_log1p=False).eval()
    path = tmp_path/'synthetic.pt'
    torch.save({'config':{'num_features':272, 'use_log1p':False},
                'model_state_dict':m.state_dict()}, path)
    teacher, cfg = load_teacher(path, torch.device('cpu'))
    assert cfg['use_log1p'] is False
    assert not teacher.training
    assert all(not param.requires_grad for param in teacher.parameters())

    X = np.arange(6*136, dtype=np.float32).reshape(6,136) / 1000.
    y = np.array([2,0,1,1,0,0],dtype=np.float32)
    q = np.array([0,0,0,1,1,1])
    trans = GlobalPercentiles(X)
    ds = QueryDataset(X,y,q,max_list_size=200)
    # 200-doc truncation leaves all 3 docs in this synthetic example.
    scores = compute_train_teacher_scores(teacher,trans,ds,torch.device('cpu'),batch_size=1)
    assert scores.shape == (6,) and np.isfinite(scores).all()
    for i in range(len(ds)):
        _, x, _, _ = ds[i]
        mask = np.ones((1,len(x)),dtype=bool)
        teacher_x = torch.from_numpy(trans.transform(x.numpy()[None],mask))
        with torch.no_grad():
            manual = teacher(teacher_x,torch.from_numpy(mask)).flatten().numpy()
        a,b = ds.offsets[i:i+2]
        assert np.allclose(scores[a:b],manual,atol=1e-6)


def test_original_percentile_checkpoint_schema(tmp_path):
    # Original percentile train.py saves weights under "model", with "log1p"
    # inherited from baseline metadata but the 272-D network does not re-log.
    m = DASALC(num_features=272, use_log1p=False)
    pt = tmp_path / 'original_format.pt'
    torch.save({'model': m.state_dict(), 'config': {'num_features': 272, 'log1p': 'on'}}, pt)
    loaded, cfg = load_teacher(pt, torch.device('cpu'))
    assert cfg['use_log1p'] is False
    assert not loaded.training
    assert set(loaded.state_dict()) == set(m.state_dict())
