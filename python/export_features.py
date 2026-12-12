# Writes the 32 features and one-hot labels as C headers for the board training code.
# Train = board A + B (600 clips), validation = val set (150), test = test set (300).
# The features are already normalised (mean 0, std 1) with the mean and std of the train set.
# training_data_mode_1.h: train, validation and test all stored in flash.
# training_data_mode_2.h: empty train arrays in RAM (the board fills them from raw audio), validation and test stored in flash.
import numpy as np
from features import N_MEL, features

OUT_MODE_1 = "firmware/device_training/training_data_mode_1.h"
OUT_MODE_2 = "firmware/device_training/training_data_mode_2.h"
MAX_TRAINING_SAMPLES = 600  # RAM space for the train set in mode 2

a = np.load("data/processed/board_A.npz")
b = np.load("data/processed/board_B.npz")
val = np.load("data/processed/val.npz")
test = np.load("data/processed/test.npz")

train_x = np.array([features(x) for x in np.concatenate([a["X"], b["X"]])])
train_y = np.concatenate([a["y"], b["y"]])
val_x = np.array([features(x) for x in val["X"]])
val_y = val["y"]
test_x = np.array([features(x) for x in test["X"]])
test_y = test["y"]

mean = train_x.mean(axis=0)
std = train_x.std(axis=0)
train_x = (train_x - mean) / std
val_x = (val_x - mean) / std
test_x = (test_x - mean) / std

# Shuffle the training samples, otherwise the board sees board A and then board B
order = np.random.default_rng(0).permutation(len(train_y))
train_x, train_y = train_x[order], train_y[order]


def c_array(name, data, c_type):
    def fmt(v):
        return f"{v:.6f}f" if c_type == "float" else str(v)

    if np.ndim(data) == 1:
        # 4 values per line, so mean and std are easy to read
        lines = [
            ", ".join(fmt(v) for v in data[i : i + 4]) for i in range(0, len(data), 4)
        ]
        return (
            f"const {c_type} {name}[{len(data)}] = {{\n    "
            + ",\n    ".join(lines)
            + "\n};\n\n"
        )
    rows = ["{" + ", ".join(fmt(v) for v in row) + "}" for row in data]
    shape = "".join(f"[{n}]" for n in np.shape(data))
    return (
        f"const {c_type} {name}{shape} = {{\n    " + ",\n    ".join(rows) + "\n};\n\n"
    )


def section(title):
    line = "// " + "-" * 77 + "\n"
    return line + f"// {title}\n" + line + "\n"


def header_start(guard, description):
    return (
        "// Made by python/export_features.py, do not edit by hand.\n"
        f"// {description}\n"
        "// Features: 32 per clip, normalised with FEATURE_MEAN and FEATURE_STD.\n"
        "// Labels: one-hot, order piano, guitar, other.\n\n"
        f"#ifndef {guard}\n#define {guard}\n\n#include <stdint.h>\n\n"
        f"#define N_FEATURES {N_MEL}\n#define N_CLASSES 3\n"
    )


def normalisation():
    return (
        section("Normalisation parameters (mean and std of the train set)")
        + c_array("FEATURE_MEAN", mean, "float")
        + c_array("FEATURE_STD", std, "float")
    )


def val_and_test():
    return (
        section("Validation set: check the model after each epoch and tune settings")
        + c_array("VAL_X", val_x, "float")
        + c_array("VAL_Y", val_y, "uint8_t")
        + section("Test set: use only once at the end, for the final accuracy")
        + c_array("TEST_X", test_x, "float")
        + c_array("TEST_Y", test_y, "uint8_t")
    )


# Mode 1: everything stored in flash
with open(OUT_MODE_1, "w") as f:
    f.write(
        header_start(
            "TRAINING_DATA_MODE_1_H",
            "Mode 1: train, validation and test sets stored in flash.",
        )
    )
    f.write(
        f"#define N_TRAIN {len(train_y)}\n#define N_VAL {len(val_y)}\n#define N_TEST {len(test_y)}\n\n"
    )
    f.write(normalisation())
    f.write(section("Training set"))
    f.write(c_array("TRAIN_X", train_x, "float"))
    f.write(c_array("TRAIN_Y", train_y, "uint8_t"))
    f.write(val_and_test())
    f.write("#endif\n")

# Mode 2: train arrays empty in RAM, validation and test in flash
with open(OUT_MODE_2, "w") as f:
    f.write(
        header_start(
            "TRAINING_DATA_MODE_2_H",
            "Mode 2: train set filled at runtime, validation and test sets stored in flash.",
        )
    )
    f.write(
        f"#define MAX_TRAINING_SAMPLES {MAX_TRAINING_SAMPLES}\n#define N_VAL {len(val_y)}\n#define N_TEST {len(test_y)}\n\n"
    )
    f.write(normalisation())
    f.write(section("Training set: allocated in RAM and filled during execution"))
    f.write("float TRAIN_X[MAX_TRAINING_SAMPLES][N_FEATURES];\n")
    f.write("uint8_t TRAIN_Y[MAX_TRAINING_SAMPLES][N_CLASSES];\n\n")
    f.write("// Actual number of samples received so far.\n")
    f.write("// This is incremented as new samples are successfully processed.\n")
    f.write("uint16_t N_TRAIN = 0;\n\n")
    f.write(val_and_test())
    f.write("#endif\n")

print("train", train_x.shape, "val", val_x.shape, "test", test_x.shape)
print("wrote", OUT_MODE_1, "and", OUT_MODE_2)
