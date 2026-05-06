"""
train_mnist.py — train a neural net on MNIST using mininet

This is the payoff: a real dataset, real classification task,
real optimizer. The model learns to recognize handwritten digits 0-9.

Architecture: 784 → 128 → 64 → 10
  - 784 inputs  : each MNIST image is 28×28 = 784 pixels, flattened
  - 128, 64     : hidden layers with ReLU activations
  - 10 outputs  : one logit per digit class (0–9)

Run with:
  pip install scikit-learn
  python train_mnist.py
"""

import numpy as np
from mininet.nn import Sequential, Linear, ReLU
from mininet.optim import Adam
from mininet.loss import cross_entropy_loss, accuracy
from mininet.data import DataLoader, load_mnist

# ------------------------------------------------------------------ #
#  Load data                                                          #
# ------------------------------------------------------------------ #
X_train, X_test, y_train, y_test = load_mnist()

train_loader = DataLoader(X_train, y_train, batch_size=64, shuffle=True)
test_loader  = DataLoader(X_test,  y_test,  batch_size=256, shuffle=False)

# ------------------------------------------------------------------ #
#  Model                                                              #
# ------------------------------------------------------------------ #
model = Sequential(
    Linear(784, 128),
    ReLU(),
    Linear(128, 64),
    ReLU(),
    Linear(64, 10),
)

print(model)
print(f"Parameters: {sum(p.data.size for p in model.parameters()):,}\n")

# ------------------------------------------------------------------ #
#  Optimizer                                                          #
# ------------------------------------------------------------------ #
optimizer = Adam(model.parameters(), lr=1e-3)

# ------------------------------------------------------------------ #
#  Training loop                                                      #
# ------------------------------------------------------------------ #
n_epochs = 5

for epoch in range(n_epochs):
    # --- Train ---
    train_losses = []
    for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
        logits = model(X_batch)
        loss = cross_entropy_loss(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_losses.append(loss.data)

        if batch_idx % 200 == 0:
            print(f"  Epoch {epoch+1} | Batch {batch_idx:4d}/{len(train_loader)} "
                  f"| Loss: {loss.data:.4f}")

    # --- Evaluate on test set ---
    test_accs = []
    for X_batch, y_batch in test_loader:
        logits = model(X_batch)
        test_accs.append(accuracy(logits, y_batch))

    print(f"\nEpoch {epoch+1}/{n_epochs} | "
          f"Train Loss: {np.mean(train_losses):.4f} | "
          f"Test Acc: {np.mean(test_accs)*100:.1f}%\n")

print("Done.")
