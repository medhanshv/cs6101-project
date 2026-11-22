import torch
from evaluate import ndcg_query


def test_ndcg_gain_and_all_zero():
    scores=torch.tensor([1.,0.,2.])
    labels=torch.tensor([0.,2.,1.])
    assert abs(ndcg_query(scores,labels,1)-1/3)<1e-6
    assert 0 < ndcg_query(scores,labels,3) <= 1.0
    assert ndcg_query(scores,torch.zeros(3),5)==0.0
