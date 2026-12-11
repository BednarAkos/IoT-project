# Federated learning with two boards (FedAvg), simulated in NumPy.
# Board A has piano + other clips, board B has guitar + other clips.

import copy

import config
import numpy as np
from features import features
from model import init_weights, loss_and_accuracy, predict, train

ROUNDS = 6  # how many times the boards exchange weights
LOCAL_EPOCHS = 3  # epochs each board trains between two exchanges


def load(name):
    # Features of one set and its labels as class numbers (0, 1, 2)
    d = np.load(f"{config.DATA_DIR}/{name}.npz")
    x = np.array([features(clip) for clip in d["X"]])
    y = d["y"].argmax(axis=1) if d["y"].ndim == 2 else d["y"]
    return x, y


def load_all():
    # Same features and normalisation as export_features.py
    data = {n: load(n) for n in ["board_A", "board_B", "val", "test"]}
    both = np.concatenate([data["board_A"][0], data["board_B"][0]])
    mean, std = both.mean(axis=0), both.std(axis=0)  # mean and std of all train clips
    for n in data:
        data[n] = ((data[n][0] - mean) / std, data[n][1])
    # Shuffle each board's clips so the classes are mixed
    for n in ["board_A", "board_B"]:
        order = np.random.default_rng(0).permutation(len(data[n][1]))
        data[n] = (data[n][0][order], data[n][1][order])
    return data


def train_on(w, data, epochs, seed):
    # Train the weights w on (x, y), w is changed in place
    train(w, data[0], data[1], epochs, config.LEARNING_RATE, config.BATCH_SIZE, seed)


def average(w1, w2):
    # FedAvg: both boards have 300 clips, so just the mean of every weight
    return {k: [(a + b) / 2 for a, b in zip(w1[k], w2[k])] for k in ("W", "b")}


def show(name, w, test):
    # Test accuracy, and how many clips of each class are recognised
    x, y = test
    acc = loss_and_accuracy(w, x, y)[1]
    pred = predict(w, x)
    per_class = [
        f"{n} {100 * (pred[y == c] == c).mean():3.0f}%"
        for c, n in enumerate(config.CLASS_NAMES)
    ]
    print(f"{name:<18} test {100 * acc:5.1f}%   ({', '.join(per_class)})")


if __name__ == "__main__":
    data = load_all()
    A, B, val, test = data["board_A"], data["board_B"], data["val"], data["test"]
    w0 = init_weights(
        config.LAYER_SIZES, config.SEED
    )  # the same start weights for everyone
    epochs = ROUNDS * LOCAL_EPOCHS  # every setup trains the same number of epochs

    # Each board alone: it never sees the other board's instrument
    for name, board in [("board A alone", A), ("board B alone", B)]:
        w = copy.deepcopy(w0)
        train_on(w, board, epochs, config.SEED)
        show(name, w, test)

    # Central: all 600 clips on one device
    w = copy.deepcopy(w0)
    train_on(
        w,
        (np.concatenate([A[0], B[0]]), np.concatenate([A[1], B[1]])),
        epochs,
        config.SEED,
    )
    show("central", w, test)

    # Federated: train locally, average, both continue from the average
    wA, wB = copy.deepcopy(w0), copy.deepcopy(w0)
    for r in range(ROUNDS):
        train_on(
            wA, A, LOCAL_EPOCHS, config.SEED + r
        )  # board A trains on its own clips
        train_on(
            wB, B, LOCAL_EPOCHS, config.SEED + r
        )  # board B trains on its own clips
        g = average(wA, wB)  # board A averages the two models
        wA, wB = copy.deepcopy(g), copy.deepcopy(g)  # both boards get the average back
        print(
            f"round {r + 1:2d}: val {100 * loss_and_accuracy(g, *val)[1]:5.1f}%  test {100 * loss_and_accuracy(g, *test)[1]:5.1f}%"
        )
    show("federated", g, test)
