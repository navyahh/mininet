"""
loss.py — loss functions

Loss functions measure how wrong the model's predictions are.
The backward pass through the loss is where training begins.
"""

import numpy as np
from mininet.tensor import Tensor


def mse_loss(pred, target):
    """
    Mean Squared Error: L = (1/n) * sum((pred - target)²)
    Used for regression problems.
    """
    diff = pred - target
    return (diff ** 2).mean()


def cross_entropy_loss(logits, targets):
    """
    Cross-entropy loss for classification.

    Takes raw logits (pre-softmax scores) and integer class labels.

    Math:
      softmax(z)_i = exp(z_i) / sum_j(exp(z_j))
      L = -log(softmax(z)[true_class])
        = -z[true_class] + log(sum_j(exp(z_j)))

    We use the log-sum-exp trick for numerical stability:
      log(sum(exp(z))) = max(z) + log(sum(exp(z - max(z))))
    This prevents overflow when z values are large.

    Parameters:
      logits  : Tensor of shape (batch_size, n_classes) — raw model output
      targets : array of ints of shape (batch_size,) — true class indices
    """
    # Softmax with numerical stability
    z = logits.data
    z_stable = z - z.max(axis=1, keepdims=True)  # subtract max per row
    exp_z = np.exp(z_stable)
    softmax = exp_z / exp_z.sum(axis=1, keepdims=True)

    n = z.shape[0]

    # Log of softmax at the true class, averaged over batch
    log_probs = np.log(softmax[np.arange(n), targets] + 1e-8)
    loss_val = -log_probs.mean()

    out = Tensor(loss_val, (logits,), 'cross_entropy')

    def _backward():
        # Gradient of cross-entropy + softmax combined:
        # dL/dz_i = (softmax_i - 1[i == true_class]) / batch_size
        grad = softmax.copy()
        grad[np.arange(n), targets] -= 1.0
        grad /= n
        logits.grad += grad

    out._backward = _backward
    return out


def accuracy(logits, targets):
    """Fraction of correct predictions. Not differentiable — just for monitoring."""
    preds = logits.data.argmax(axis=1)
    return (preds == targets).mean()
