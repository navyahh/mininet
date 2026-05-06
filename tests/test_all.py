"""
tests/test_all.py — verify gradients and layer behavior

Run with: python tests/test_all.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from mininet.tensor import Tensor
from mininet.nn import Linear, Sequential, ReLU
from mininet.optim import SGD, Adam
from mininet.loss import mse_loss, cross_entropy_loss


def test_matmul_grad():
    """Matrix multiply gradient check against finite differences."""
    A = Tensor(np.random.randn(3, 4))
    B = Tensor(np.random.randn(4, 5))
    C = A @ B
    C.sum().backward()

    # Finite difference check for A
    eps = 1e-5
    numerical_grad = np.zeros_like(A.data)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            A.data[i, j] += eps
            f_plus = (A @ B).data.sum()
            A.data[i, j] -= 2 * eps
            f_minus = (A @ B).data.sum()
            A.data[i, j] += eps
            numerical_grad[i, j] = (f_plus - f_minus) / (2 * eps)

    assert np.allclose(A.grad, numerical_grad, atol=1e-4), \
        f"matmul gradient mismatch\nanalytic:\n{A.grad}\nnumerical:\n{numerical_grad}"
    print("✓ matmul gradient matches finite differences")


def test_mse_loss():
    pred   = Tensor(np.array([[1.0, 2.0, 3.0]]))
    target = Tensor(np.array([[1.0, 2.0, 3.0]]))
    loss = mse_loss(pred, target)
    assert abs(loss.data) < 1e-10, "MSE of identical tensors should be 0"
    print("✓ MSE loss = 0 for identical tensors")


def test_cross_entropy():
    # High logit for correct class → low loss
    logits = Tensor(np.array([[10.0, 0.0, 0.0]]))
    targets = np.array([0])
    loss = cross_entropy_loss(logits, targets)
    assert loss.data < 0.01, f"Expected low loss, got {loss.data}"
    print(f"✓ Cross-entropy loss for confident correct prediction: {loss.data:.6f}")


def test_cross_entropy_backward():
    logits = Tensor(np.random.randn(4, 3))
    targets = np.array([0, 1, 2, 0])
    loss = cross_entropy_loss(logits, targets)
    loss.backward()
    assert logits.grad.shape == logits.shape, "Gradient shape mismatch"
    print("✓ Cross-entropy backward produces correct gradient shape")


def test_linear_layer():
    layer = Linear(4, 3)
    x = Tensor(np.random.randn(5, 4))  # batch of 5
    out = layer(x)
    assert out.shape == (5, 3), f"Expected (5,3), got {out.shape}"
    out.sum().backward()
    assert layer.W.grad.shape == layer.W.shape
    print("✓ Linear layer forward + backward correct shapes")


def test_adam_step():
    """Adam should reduce loss on a simple problem."""
    np.random.seed(0)
    model = Sequential(Linear(2, 4), ReLU(), Linear(4, 1))
    optimizer = Adam(model.parameters(), lr=1e-2)

    X = Tensor(np.random.randn(20, 2))
    y = Tensor(np.random.randn(20, 1))

    losses = []
    for _ in range(50):
        pred = model(X)
        loss = mse_loss(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.data)

    assert losses[-1] < losses[0], "Adam failed to reduce loss"
    print(f"✓ Adam reduced loss: {losses[0]:.4f} → {losses[-1]:.4f}")


if __name__ == "__main__":
    test_matmul_grad()
    test_mse_loss()
    test_cross_entropy()
    test_cross_entropy_backward()
    test_linear_layer()
    test_adam_step()
    print("\nAll tests passed.")
