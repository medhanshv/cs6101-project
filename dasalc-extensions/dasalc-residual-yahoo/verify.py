#!/usr/bin/env python3
"""Opt-in, small CPU synthetic architecture/gradient checks (never called by job)."""
import torch
from model import ResidualDASALC
from train import TrainConfig, build_model, softmax_ranking_loss


def main():
    torch.set_num_threads(2)
    x = torch.randn(2, 7, 700)
    mask = torch.tensor([[1,1,1,1,1,0,0],[1,1,1,0,0,0,0]],dtype=torch.bool)
    labels = torch.tensor([[3.,1.,0.,2.,0.,0.,0.],[1.,0.,2.,0.,0.,0.,0.]])
    for layers in (2,3,4,5,6):
        for width in (512,1024):
            for residual in (True,False):
                cfg=TrainConfig(num_dnn_layers=layers,hidden_layer_size=width,
                                noise_sigma=0.5,pointwise_residual=residual)
                net=build_model(cfg)
                scores=net(x,mask)
                assert scores.shape == (2,7)
                assert torch.isfinite(scores).all()
                assert torch.equal(scores[~mask],torch.zeros_like(scores[~mask]))
                loss=softmax_ranking_loss(scores,labels,mask)
                loss.backward()
                assert torch.isfinite(loss)
                assert all(torch.isfinite(p.grad).all() for p in net.parameters()
                           if p.grad is not None)
                if residual:
                    assert hasattr(net.dnn_blocks[0].shortcut, 'weight')
                    assert all(isinstance(b.shortcut,torch.nn.Identity)
                               for b in net.dnn_blocks[1:])
                else:
                    assert all(b.shortcut is None for b in net.dnn_blocks)
                print(f'OK: layers={layers} width={width} residual={residual}')
    print('All synthetic forward/backward checks passed.')


if __name__ == '__main__':
    main()
