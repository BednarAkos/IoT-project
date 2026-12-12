# Writes .h for fed learning: initial_weights.h, training_data_board_A.h (own 300 clips + shared validation/test), training_data_board_B.h (own 300 clips + shared validation/test)
import config
import numpy as np
from federated import load_all
from model import flatten, init_weights

OUT = "firmware/device_training/"


def c_array(name, x, c_type):
    # A 2D array as C code, one row per line
    fmt = (lambda v: f"{v:.6f}f") if c_type == "float" else str
    rows = ["{" + ", ".join(fmt(v) for v in row) + "}" for row in x]
    return (
        f"const {c_type} {name}[{len(x)}][{len(x[0])}] = {{\n    "
        + ",\n    ".join(rows)
        + "\n};\n\n"
    )


def one_hot(y):
    # Class number 0, 1, 2 -> {1,0,0}, {0,1,0}, {0,0,1}
    return np.eye(config.N_CLASSES, dtype=np.uint8)[y]


# Start weights (order W1, b1, W2, b2, same as the board)
w = flatten(init_weights(config.LAYER_SIZES, config.SEED))
lines = [", ".join(f"{v:.8f}f" for v in w[i : i + 6]) for i in range(0, len(w), 6)]
with open(OUT + "initial_weights.h", "w") as f:
    f.write("// Made by python/export_federated.py, do not edit by hand.\n")
    f.write("// Order: W1 (32x8, row by row), b1 (8), W2 (8x3), b2 (3).\n\n")
    f.write("#pragma once\n\n")
    f.write("#ifndef INITIAL_WEIGHTS_H\n#define INITIAL_WEIGHTS_H\n\n")
    f.write(f"#define N_WEIGHTS {len(w)}\n\n")
    f.write(
        "const float INITIAL_WEIGHTS[N_WEIGHTS] = {\n    "
        + ",\n    ".join(lines)
        + "\n};\n\n#endif\n"
    )
print("weights:", len(w), " sum:", round(float(w.sum()), 6))

# Data of each board (same normalisation as the simulation)
data = load_all()
val_x, val_y = data["val"]
test_x, test_y = data["test"]
for board in ["A", "B"]:
    x, y = data["board_" + board]
    with open(f"{OUT}training_data_board_{board}.h", "w") as f:
        f.write("// Made by python/export_federated.py, do not edit by hand.\n")
        f.write(
            f"// Board {board}: its own train clips, shared validation and test sets.\n"
        )
        f.write("// Labels one-hot: piano, guitar, other.\n\n")
        f.write(
            f"#ifndef TRAINING_DATA_BOARD_{board}_H\n#define TRAINING_DATA_BOARD_{board}_H\n\n#include <stdint.h>\n\n"
        )
        f.write(
            f"#define N_FEATURES {x.shape[1]}\n#define N_CLASSES {config.N_CLASSES}\n"
        )
        f.write(
            f"#define N_TRAIN {len(y)}\n#define N_VAL {len(val_y)}\n#define N_TEST {len(test_y)}\n\n"
        )
        f.write(
            c_array("TRAIN_X", x, "float") + c_array("TRAIN_Y", one_hot(y), "uint8_t")
        )
        f.write(
            c_array("VAL_X", val_x, "float")
            + c_array("VAL_Y", one_hot(val_y), "uint8_t")
        )
        f.write(
            c_array("TEST_X", test_x, "float")
            + c_array("TEST_Y", one_hot(test_y), "uint8_t")
        )
        f.write("#endif\n")
    print(f"board {board}: {len(y)} train clips, classes {np.bincount(y, minlength=3)}")
