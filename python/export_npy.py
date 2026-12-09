# Save the raw audio clips (16000 samples each) as .npy files.
import os

import numpy as np

os.makedirs("data/export", exist_ok=True)


def load(name):
    d = np.load(f"data/processed/{name}.npz")
    return d["X"], d["y"].argmax(
        axis=1
    )  # audio, class number (0 piano, 1 guitar, 2 other)


order = ["board_A", "board_B", "val", "test"]
sets = {n: load(n) for n in order}

# One pair of files per board (federated learning)
for n in ["board_A", "board_B"]:
    np.save(f"data/export/{n}_x.npy", sets[n][0])
    np.save(f"data/export/{n}_y.npy", sets[n][1])

# Everything together, plus a marker per clip: 0 = train, 1 = val, 2 = test
sizes = [len(sets[n][1]) for n in order]
np.save("data/export/all_x.npy", np.concatenate([sets[n][0] for n in order]))
np.save("data/export/all_y.npy", np.concatenate([sets[n][1] for n in order]))
np.save("data/export/all_split.npy", np.repeat([0, 0, 1, 2], sizes))
