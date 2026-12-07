# Small neural network in NumPy, the Python twin of the C++ network on the Arduino.
# Same maths and same weight order (W1, b1, W2, b2) as the C++ code.

import numpy as np


def count_params(layer_sizes):
    # Weights plus biases of every layer
    return sum(a * b + b for a, b in zip(layer_sizes[:-1], layer_sizes[1:]))


def init_weights(layer_sizes, seed):
    # Small random weights (scaled by the number of inputs), biases start at zero
    rng = np.random.default_rng(seed)
    w = {"W": [], "b": []}
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        w["W"].append(rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_out)))
        w["b"].append(np.zeros(n_out))
    return w


def activate(z, activation):
    # The non-linearity of the hidden layers
    if activation.lower() == "relu":  # lower so that "ReLU" or "relu" both work
        return np.maximum(0, z)
    if activation.lower() == "tanh":
        return np.tanh(z)
    raise ValueError("activation must be relu or tanh")


def forward(w, X, activation="relu"):
    # X has one row per sample. Returns the output of every layer (the last one is the probabilities)
    outputs = [X]
    n_layers = len(w["W"])
    for i in range(n_layers):
        z = outputs[-1] @ w["W"][i] + w["b"][i]
        if i < n_layers - 1:
            outputs.append(activate(z, activation))
        else:
            # Output layer: softmax turns the scores into probabilities that sum to 1
            e = np.exp(z - z.max(axis=1, keepdims=True))
            outputs.append(e / e.sum(axis=1, keepdims=True))
    return outputs


def train_step(w, X, y, lr, activation="relu"):
    # One update from a batch (batch of 1 = what the Arduino does)
    outputs = forward(w, X, activation)

    # Error at the output: probabilities minus the correct answer (1 for the true class)
    delta = outputs[-1].copy()
    delta[np.arange(len(y)), y] -= 1
    delta /= len(y)

    # Go backwards through the layers: gradient, pass the error on, then update
    for i in reversed(range(len(w["W"]))):
        grad_W = outputs[i].T @ delta
        grad_b = delta.sum(axis=0)
        if i > 0:
            delta = delta @ w["W"][i].T
            # Derivative of the activation: ReLU is 1 when active, tanh is 1 - h^2
            if activation.lower() == "relu":
                delta = delta * (outputs[i] > 0)
            else:
                delta = delta * (1 - outputs[i] ** 2)
        w["W"][i] -= lr * grad_W
        w["b"][i] -= lr * grad_b


def loss_and_accuracy(w, X, y, activation="relu"):
    # Average cross-entropy loss and fraction of correct predictions
    probs = forward(w, X, activation)[-1]
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    accuracy = (probs.argmax(axis=1) == y).mean()
    return loss, accuracy


def train(
    w, X, y, epochs, lr, batch_size, seed, activation="relu", X_val=None, y_val=None
):
    # Several passes over the data in random order. Returns the curves per epoch
    rng = np.random.default_rng(seed)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            idx = order[start : start + batch_size]
            train_step(w, X[idx], y[idx], lr, activation)
        loss, acc = loss_and_accuracy(w, X, y, activation)
        history["train_loss"].append(loss)
        history["train_acc"].append(acc)
        if X_val is not None:
            loss, acc = loss_and_accuracy(w, X_val, y_val, activation)
            history["val_loss"].append(loss)
            history["val_acc"].append(acc)
    return history


def predict(w, X, activation="relu"):
    # Most likely class for every row of X
    return forward(w, X, activation)[-1].argmax(axis=1)


def confusion_matrix(y_true, y_pred, n_classes):
    # Rows = true class, columns = predicted class
    m = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def flatten(w):
    # All weights in one list, same order as in the C++ code: W1, b1, W2, b2, ...
    parts = []
    for W, b in zip(w["W"], w["b"]):
        parts += [W.ravel(), b]
    return np.concatenate(parts)


def quantize_int8(w):
    # Round every weight matrix to 8-bit integers and back (what we would send over Bluetooth)
    q = {"W": [], "b": []}
    for key in ("W", "b"):
        for a in w[key]:
            scale = np.abs(a).max() / 127 + 1e-12
            q[key].append(np.round(a / scale).clip(-127, 127) * scale)
    return q
