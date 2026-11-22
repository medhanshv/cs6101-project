#!/usr/bin/env python3
"""OPTIONAL synthetic smoke checks. Not run automatically or by the author.

Run manually: ../../.venv-prajna/bin/python verify.py
Tests all depths/widths/sigmas, first learned shortcut and remaining identity
shortcuts, output shape and masked values, finite gradients, parameter counts.
"""
from __future__ import annotations

import torch
from torch import nn

from model import ResidualDASALC


def main():
    torch.manual_seed(0)
    for hidden in (512, 1024):
        prev_params = 0
        for layers in (2, 3, 4, 5, 6):
            counts = []
            for sigma in (0.5, 1.0):
                model = ResidualDASALC(num_dnn_layers=layers,
                                       hidden_layer_size=hidden,
                                       noise_sigma=sigma)
                assert len(model.dnn_blocks) == layers
                assert isinstance(model.dnn_blocks[0].shortcut, nn.Linear)
                assert model.dnn_blocks[0].shortcut.in_features == 136
                assert model.dnn_blocks[0].shortcut.out_features == hidden
                assert all(isinstance(b.shortcut, nn.Identity)
                           for b in model.dnn_blocks[1:])
                assert model.h_out.in_features == hidden
                assert model.h_out.out_features == hidden
                X = torch.randn(2, 7, 136)
                mask = torch.tensor([[True, True, True, True, False, False, False],
                                     [True, True, True, True, True, True, False]])
                model.train()
                scores = model(X, mask)
                assert scores.shape == (2, 7)
                assert (scores[~mask] == 0).all()
                assert torch.isfinite(scores).all()
                loss = scores[mask].square().sum()
                loss.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all()
                           for p in model.parameters())
                counts.append(sum(p.numel() for p in model.parameters()
                                  if p.requires_grad))
            assert counts[0] == counts[1]  # sigma cannot change parameter count
            assert counts[0] > prev_params
            prev_params = counts[0]
            print(f"PASS: layers={layers}, hidden={hidden}, params={counts[0]:,}")
    print("All synthetic smoke checks passed.")


if __name__ == "__main__":
    main()
