"""
optim.py — optimizers

Implements SGD (with optional momentum) and Adam.

The key idea: optimizers use the gradient computed by .backward()
to update the parameters. They differ in *how* they use that gradient.
"""

import numpy as np


class SGD:
    """
    Stochastic Gradient Descent with optional momentum.

    Vanilla SGD:
      w ← w - lr * ∂L/∂w

    With momentum (Polyak 1964):
      v ← β*v + ∂L/∂w       (accumulate a velocity)
      w ← w - lr * v

    Momentum helps because:
      - It dampens oscillations in high-curvature directions
      - It accelerates in low-curvature directions
      - Intuition: a ball rolling downhill builds up speed in consistent directions
    """

    def __init__(self, parameters, lr=0.01, momentum=0.0):
        self.parameters = parameters
        self.lr = lr
        self.momentum = momentum
        # velocity buffers — one per parameter, initialized to zero
        self.velocities = [np.zeros_like(p.data) for p in parameters]

    def step(self):
        for p, v in zip(self.parameters, self.velocities):
            if self.momentum > 0:
                v[:] = self.momentum * v + p.grad
                p.data -= self.lr * v
            else:
                p.data -= self.lr * p.grad

    def zero_grad(self):
        for p in self.parameters:
            p.zero_grad()


class Adam:
    """
    Adam optimizer (Kingma & Ba, 2014).

    Adam tracks two moments of the gradient:
      m ← β1*m + (1-β1)*g          first moment  (mean of gradients)
      v ← β2*v + (1-β2)*g²         second moment (variance of gradients)

    Bias-corrected estimates (important early in training when m,v≈0):
      m̂ = m / (1 - β1^t)
      v̂ = v / (1 - β2^t)

    Update:
      w ← w - lr * m̂ / (sqrt(v̂) + ε)

    Why this works:
      - Dividing by sqrt(v̂) gives each parameter its own adaptive learning rate
      - Parameters with consistently large gradients get smaller effective lr
      - Parameters with small/noisy gradients get larger effective lr
      - This makes Adam robust across very different problem types

    Defaults β1=0.9, β2=0.999 work well in practice for nearly everything.
    """

    def __init__(self, parameters, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.parameters = parameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0  # timestep

        self.m = [np.zeros_like(p.data) for p in parameters]  # first moments
        self.v = [np.zeros_like(p.data) for p in parameters]  # second moments

    def step(self):
        self.t += 1
        for p, m, v in zip(self.parameters, self.m, self.v):
            g = p.grad

            # Update biased moment estimates
            m[:] = self.beta1 * m + (1 - self.beta1) * g
            v[:] = self.beta2 * v + (1 - self.beta2) * g**2

            # Bias correction
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)

            # Update parameters
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.parameters:
            p.zero_grad()
