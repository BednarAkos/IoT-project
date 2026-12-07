# Builds the data for the two boards and the shared test set.
# Board A: piano + other, board B: distorted guitar + other.
# Every set is a list of 1 s clips (16 kHz, int16) with one-hot labels (piano, guitar, other).

import csv
import glob
import random

import numpy as np
import soundfile as sf

# Settings
SMALL_DIR = "data/processed/small_dataset"
SPEECH_DIR = "data/raw/speech_commands"
OUT_DIR = "data/processed"
WIN = 16000  # 1 second at 16 kHz
MIN_RMS = 0.003  # windows quieter than this are treated as silence
N_TRAIN, N_VAL, N_TEST = 150, 50, 100  # windows per class
NOISE_PART = 0.3  # part of "other" that is background noise, the rest is speech
PIANO, GUITAR, OTHER = 0, 1, 2

# Each noise recording goes to one set only
NOISE_FILES = {
    "A": ["doing_the_dishes", "dude_miaowing"],  # dude_miaowing is mostly silent
    "B": ["exercise_bike", "pink_noise"],
    "val": ["white_noise"],
    "test": ["running_tap"],
}

random.seed(42)


def load(path):
    x, _ = sf.read(path, dtype="int16")
    x = x[:WIN]
    return np.pad(x, (0, WIN - len(x)))  # some spoken words are shorter than 1 s


def loud(x):  # compute RMS and check if it is above threshold of silence
    return np.sqrt(np.mean((x / 32768) ** 2)) > MIN_RMS


def pick(paths, n):
    # Keep the first n windows that are not silent
    out = []
    for p in paths:
        x = load(p)
        if loud(x):
            out.append((p, x))
        if len(out) == n:
            return out
    raise ValueError(f"only {len(out)} windows, need {n}")


def instrument(name, subset, n):
    rows = [
        r for r in meta if r["instrument"] == name and r["original_subset"] == subset
    ]
    random.shuffle(rows)
    # Take one window per song in turn, so all songs are used about equally
    count = {}
    for r in rows:
        count[r["song_id"]] = count.get(r["song_id"], 0) + 1
        r["turn"] = count[r["song_id"]]
    rows.sort(key=lambda r: r["turn"])
    return pick([f"{SMALL_DIR}/audio/{r['file']}" for r in rows], n)


def noise(names, n):
    # Cut the long noise recordings into 1 s windows
    windows = []
    for name in names:
        x, _ = sf.read(f"{SPEECH_DIR}/_background_noise_/{name}.wav", dtype="int16")
        for k in range(len(x) // WIN):
            w = x[k * WIN : (k + 1) * WIN]
            if loud(w):
                windows.append((f"{name}.wav#{k}", w))
    random.shuffle(windows)
    return windows[:n]


def save(name, groups):
    # groups: list of (windows, label)
    X, y, files = [], [], []
    for windows, label in groups:
        for p, x in windows:
            X.append(x)
            y.append(label)
            files.append(p)
    order = np.random.default_rng(42).permutation(len(y))
    X, y, files = np.array(X)[order], np.array(y)[order], np.array(files)[order]
    y = np.eye(3, dtype=np.uint8)[
        y
    ]  # one-hot: piano [1,0,0], guitar [0,1,0], other [0,0,1]
    np.savez(f"{OUT_DIR}/{name}.npz", X=X, y=y, files=files)
    print(name, np.shape(X), np.shape(y), "per class:", y.sum(axis=0))


meta = list(csv.DictReader(open(f"{SMALL_DIR}/metadata.csv")))

# Spoken words: use the official Speech Commands lists, they never put one speaker in two lists
val_list = set(open(f"{SPEECH_DIR}/validation_list.txt").read().split())
test_list = set(open(f"{SPEECH_DIR}/testing_list.txt").read().split())
all_words = []
for p in glob.glob(f"{SPEECH_DIR}/*/*.wav"):
    p = p.replace("\\", "/")
    if "_background_noise_" not in p:
        all_words.append(p[len(SPEECH_DIR) + 1 :])  # e.g. "yes/0a7c2a8d_nohash_0.wav"
train_words = [w for w in all_words if w not in val_list and w not in test_list]
val_words = [w for w in all_words if w in val_list]
test_words = [w for w in all_words if w in test_list]
for words in (train_words, val_words, test_words):
    words.sort()
    random.shuffle(words)


def other(words, set_name, n):
    n_noise = round(NOISE_PART * n)
    speech = pick([f"{SPEECH_DIR}/{w}" for w in words], n - n_noise)
    return speech + noise(NOISE_FILES[set_name], n_noise)


# Board A and B get different spoken words: split the training list in two halves
half = len(train_words) // 2
save(
    "board_A",
    [
        (instrument("piano", "training", N_TRAIN), PIANO),
        (other(train_words[:half], "A", N_TRAIN), OTHER),
    ],
)
save(
    "board_B",
    [
        (instrument("dist_guitar", "training", N_TRAIN), GUITAR),
        (other(train_words[half:], "B", N_TRAIN), OTHER),
    ],
)
save(
    "val",
    [
        (instrument("piano", "validation", N_VAL), PIANO),
        (instrument("dist_guitar", "validation", N_VAL), GUITAR),
        (other(val_words, "val", N_VAL), OTHER),
    ],
)
save(
    "test",
    [
        (instrument("piano", "test", N_TEST), PIANO),
        (instrument("dist_guitar", "test", N_TEST), GUITAR),
        (other(test_words, "test", N_TEST), OTHER),
    ],
)
