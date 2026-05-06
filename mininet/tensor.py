"""
tensor.py — numpy-backed Tensor with automatic differentiation

This is the upgrade from micrograd's scalar Value to real tensors.
Same core idea — a computation graph with chain-rule backprop —
but now each node holds a numpy array instead of a single float.

This is essentially what PyTorch's Tensor does under the hood.
"""

import numpy as np


class Tensor:
    """
    A numpy array that tracks gradients through a computation graph.

    Attributes:
        data        : numpy array holding the actual values
        grad        : numpy array holding dL/d(self), same shape as data
        _backward   : function that propagates gradients to inputs
        _prev       : set of Tensors that produced this one
        requires_grad: whether to track gradients for this tensor
    """

    def __init__(self, data, _children=(), _op='', requires_grad=True):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.requires_grad = requires_grad

    @property
    def shape(self):
        return self.data.shape

    @property
    def T(self):
        out = Tensor(self.data.T, (self,), 'T')
        def _backward():
            self.grad += out.grad.T
        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    #  Forward operations                                                 #
    # ------------------------------------------------------------------ #

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data + other.data, (self, other), '+')

        def _backward():
            # Addition: gradient flows through unchanged.
            # But we need to handle broadcasting — if shapes differ,
            # sum over the broadcast dimensions to get back to original shape.
            self.grad  += _unbroadcast(out.grad, self.shape)
            other.grad += _unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad  += _unbroadcast(other.data * out.grad, self.shape)
            other.grad += _unbroadcast(self.data  * out.grad, other.shape)

        out._backward = _backward
        return out

    def __matmul__(self, other):
        """
        Matrix multiplication: out = self @ other

        Gradient derivation:
          If out = A @ B, then:
            dL/dA = dL/dout @ B.T
            dL/dB = A.T @ dL/dout
          This is the matrix calculus chain rule — directly analogous
          to scalar multiplication but for matrices.
        """
        out = Tensor(self.data @ other.data, (self, other), '@')

        def _backward():
            self.grad  += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        out = Tensor(self.data ** exponent, (self,), f'**{exponent}')

        def _backward():
            self.grad += exponent * (self.data ** (exponent - 1)) * out.grad

        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), 'sum')

        def _backward():
            # Gradient of sum: ones in the shape of the input,
            # broadcast back if we summed over an axis
            self.grad += np.broadcast_to(out.grad, self.shape)

        out._backward = _backward
        return out

    def mean(self, axis=None):
        out = Tensor(self.data.mean(axis=axis), (self,), 'mean')

        def _backward():
            n = self.data.size if axis is None else self.shape[axis]
            self.grad += np.broadcast_to(out.grad, self.shape) / n

        out._backward = _backward
        return out

    def exp(self):
        out = Tensor(np.exp(self.data), (self,), 'exp')

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data + 1e-8), (self,), 'log')  # +eps for stability

        def _backward():
            self.grad += out.grad / (self.data + 1e-8)

        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,), 'relu')

        def _backward():
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,), 'tanh')

        def _backward():
            self.grad += (1.0 - t**2) * out.grad

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    #  Backward pass                                                      #
    # ------------------------------------------------------------------ #

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    # ------------------------------------------------------------------ #
    #  Convenience                                                        #
    # ------------------------------------------------------------------ #

    def __neg__(self):         return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other):  return self + (-other)
    def __rsub__(self, other): return Tensor(other) + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other):  return self * other**-1

    def __repr__(self):
        return f"Tensor(shape={self.shape}, data=\n{self.data})"


def _unbroadcast(grad, shape):
    """
    Reverse numpy broadcasting: sum over axes that were broadcast.
    Needed so gradients have the right shape to accumulate into.
    """
    # Sum over leading dimensions if grad has more dims than target
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # Sum over axes where target shape is 1 (was broadcast)
    for i, (g, s) in enumerate(zip(grad.shape, shape)):
        if s == 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad
