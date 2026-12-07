# Writes the 32 features and one-hot labels as a C header, so the training code on the
# Arduino can be tested before the board computes its own features.
# Train = board A + B (600 clips), test = validation set (150 clips).
# The features are already normalised (mean 0, std 1) with the mean and std of the train set.

import numpy as np
from features import N_MEL, features

OUT = "firmware/device_training/training_data.h"

a = np.load("data/processed/board_A.npz")
b = np.load("data/processed/board_B.npz")
val = np.load("data/processed/val.npz")

train_x = np.array([features(x) for x in np.concatenate([a["X"], b["X"]])])
train_y = np.concatenate([a["y"], b["y"]])
test_x = np.array([features(x) for x in val["X"]])
test_y = val["y"]

mean = train_x.mean(axis=0)
std = train_x.std(axis=0)
train_x = (train_x - mean) / std
test_x = (test_x - mean) / std

# Shuffle the training samples, otherwise the board sees board A and then board B
order = np.random.default_rng(0).permutation(len(train_y))
train_x, train_y = train_x[order], train_y[order]


def c_array(name, data, c_type):
    if c_type == "float":
        rows = [
            "{" + ", ".join(f"{v:.6f}f" for v in row) + "}"
            for row in np.atleast_2d(data)
        ]
    else:
        rows = [
            "{" + ", ".join(str(v) for v in row) + "}" for row in np.atleast_2d(data)
        ]
    if np.ndim(data) == 1:
        return f"const {c_type} {name}[{len(data)}] = {rows[0]};\n\n"
    shape = "".join(f"[{n}]" for n in np.shape(data))
    return f"const {c_type} {name}{shape} = {{\n  " + ",\n  ".join(rows) + "\n};\n\n"


with open(OUT, "w") as f:
    f.write("// Made by python/export_features.py, do not edit by hand.\n")
    f.write("// Features: 32 per clip, normalised with FEATURE_MEAN and FEATURE_STD.\n")
    f.write("// Labels: one-hot, order piano, guitar, other.\n\n")
    f.write(
        "#ifndef TRAINING_DATA_H\n#define TRAINING_DATA_H\n\n#include <stdint.h>\n\n"
    )
    f.write(f"#define N_FEATURES {N_MEL}\n#define N_CLASSES 3\n")
    f.write(f"#define N_TRAIN {len(train_y)}\n#define N_TEST {len(test_y)}\n\n")
    f.write(c_array("FEATURE_MEAN", mean, "float"))
    f.write(c_array("FEATURE_STD", std, "float"))
    f.write(c_array("TRAIN_X", train_x, "float"))
    f.write(c_array("TRAIN_Y", train_y, "uint8_t"))
    f.write(c_array("TEST_X", test_x, "float"))
    f.write(c_array("TEST_Y", test_y, "uint8_t"))
    f.write("#endif\n")

print("wrote", OUT, "train", np.shape(train_x), "test", np.shape(test_x))
