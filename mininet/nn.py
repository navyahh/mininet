"""
nn.py — neural network layers built on Tensor

Mirrors the PyTorch API closely so switching later is easy:
  mininet.nn.Linear  →  torch.nn.Linear
  mininet.nn.Sequential  →  torch.nn.Sequential
"""

import numpy as np
from mininet.tensor import Tensor


class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def parameters(self):
        return []


class Linear(Module):
    """
    Fully connected layer: out = x @ W.T + b

    Weight initialization uses Kaiming (He) initialization:
      W ~ N(0, sqrt(2/n_in))
    This keeps the variance of activations stable through deep networks
    — derived from making Var(output) = Var(input) for ReLU networks.
    """

    def __init__(self, in_features, out_features, bias=True):
        # Kaiming initialization
        std = np.sqrt(2.0 / in_features)
        self.W = Tensor(np.random.randn(out_features, in_features) * std)
        self.b = Tensor(np.zeros(out_features)) if bias else None

    def __call__(self, x):
        out = x @ self.W.T
        if self.b is not None:
            out = out + self.b
        return out

    def parameters(self):
        return [self.W, self.b] if self.b is not None else [self.W]

    def __repr__(self):
        return f"Linear({self.W.shape[1]} → {self.W.shape[0]})"


class ReLU(Module):
    def __call__(self, x):
        return x.relu()

    def parameters(self):
        return []


class Tanh(Module):
    def __call__(self, x):
        return x.tanh()

    def parameters(self):
        return []


class Sequential(Module):
    """
    Chain layers together. Identical API to torch.nn.Sequential.

    Example:
        model = Sequential(
            Linear(784, 128),
            ReLU(),
            Linear(128, 64),
            ReLU(),
            Linear(64, 10),
        )
    """

    def __init__(self, *layers):
        self.layers = list(layers)

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        layer_str = '\n  '.join(str(l) for l in self.layers)
        return f"Sequential(\n  {layer_str}\n)"
