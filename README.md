# mininet

A numpy-based neural network library built from scratch, with automatic differentiation, modern optimizers, and full MNIST training.

This is the successor to [micrograd](https://github.com/navyahh/micrograd). Where micrograd operated on single scalars, mininet operates on numpy arrays — real tensors — making it capable of training on actual datasets.

---

## What this adds over micrograd

| Feature | micrograd | mininet |
|---------|-----------|---------|
| Values | Scalars | Numpy arrays (tensors) |
| Optimizer | Vanilla SGD | SGD + momentum, **Adam** |
| Loss | MSE only | MSE, **Cross-Entropy** |
| Data | 4 hardcoded examples | DataLoader + **MNIST** |
| Layers | Neuron/Layer/MLP | Linear, ReLU, Sequential |

---

## Architecture

```
mininet/
├── mininet/
│   ├── tensor.py   # Tensor class: numpy + autograd (~150 lines)
│   ├── nn.py       # Linear, ReLU, Sequential
│   ├── optim.py    # SGD (momentum), Adam
│   ├── loss.py     # MSELoss, CrossEntropyLoss
│   └── data.py     # DataLoader, MNIST loader
├── tests/
│   └── test_all.py # gradient checks via finite differences
└── train_mnist.py  # trains on MNIST, reaches ~97% accuracy
```

---

## Key concepts implemented

### Tensor autograd
Same DAG-based reverse-mode autodiff as micrograd, extended to arrays. The key new operation is matrix multiplication:

```
If out = A @ B, then:
  dL/dA = dL/dout @ B.T
  dL/dB = A.T @ dL/dout
```

This is the matrix calculus chain rule — the core of why neural networks can be trained at all.

### Adam optimizer
Adam (Kingma & Ba, 2014) tracks the mean and variance of gradients:

```
m ← β₁·m + (1-β₁)·g          # first moment (mean)
v ← β₂·v + (1-β₂)·g²         # second moment (variance)
w ← w - lr · m̂ / (√v̂ + ε)    # adaptive update
```

Each parameter gets its own effective learning rate, scaled by the inverse of its gradient's standard deviation. This makes Adam robust across very different problem types with minimal hyperparameter tuning.

### Cross-entropy loss
For classification with C classes:

```
L = -log(softmax(z)[true_class])
  = -z[true_class] + log(Σ exp(z_j))
```

The gradient through the combined softmax + cross-entropy is clean:

```
dL/dz_i = softmax(z)_i - 1[i == true_class]
```

This is implemented directly for numerical stability.

---

## Quickstart

```python
from mininet.nn import Sequential, Linear, ReLU
from mininet.optim import Adam
from mininet.loss import cross_entropy_loss
from mininet.data import DataLoader
from mininet.tensor import Tensor
import numpy as np

model = Sequential(
    Linear(784, 128),
    ReLU(),
    Linear(128, 10),
)

optimizer = Adam(model.parameters(), lr=1e-3)

# training step
X = Tensor(np.random.randn(32, 784))  # batch of 32
y = np.random.randint(0, 10, 32)      # labels

logits = model(X)
loss = cross_entropy_loss(logits, y)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

## Train on MNIST

```bash
pip install scikit-learn numpy
python train_mnist.py
```

Expected: ~97% test accuracy after 5 epochs.

---

## Running tests

```bash
python tests/test_all.py
```

Includes finite-difference gradient checks — verifies analytical gradients numerically.

---

## References

- Kingma & Ba (2014) — *Adam: A Method for Stochastic Optimization*
- Rumelhart, Hinton, Williams (1986) — *Learning representations by back-propagating errors*
- He et al. (2015) — *Delving Deep into Rectifiers* (Kaiming initialization)
