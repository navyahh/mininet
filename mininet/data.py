"""
data.py — data loading utilities

DataLoader handles batching and shuffling, so your training loop
stays clean and doesn't have to think about indexing.
"""

import numpy as np
from mininet.tensor import Tensor


class DataLoader:
    """
    Yields batches of (X, y) from numpy arrays.

    Parameters:
      X         : numpy array of inputs, shape (n_samples, ...)
      y         : numpy array of labels, shape (n_samples,)
      batch_size: number of samples per batch
      shuffle   : whether to shuffle before each epoch
    """

    def __init__(self, X, y, batch_size=32, shuffle=True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        n = len(self.X)
        indices = np.random.permutation(n) if self.shuffle else np.arange(n)

        for start in range(0, n, self.batch_size):
            batch_idx = indices[start:start + self.batch_size]
            X_batch = Tensor(self.X[batch_idx])
            y_batch = self.y[batch_idx]  # labels stay as numpy (not Tensor)
            yield X_batch, y_batch

    def __len__(self):
        return len(self.X) // self.batch_size


def load_mnist():
    """
    Download and return MNIST as numpy arrays.
    Uses sklearn's fetch_openml — install with: pip install scikit-learn
    Returns: X_train, X_test, y_train, y_test (normalized to [0, 1])
    """
    try:
        from sklearn.datasets import fetch_openml
    except ImportError:
        raise ImportError("Install scikit-learn: pip install scikit-learn")

    print("Downloading MNIST (this takes a minute the first time)...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X, y = mnist.data / 255.0, mnist.target.astype(int)

    # Standard split: 60k train, 10k test
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]

    print(f"Loaded: train={X_train.shape}, test={X_test.shape}")
    return X_train, X_test, y_train, y_test
