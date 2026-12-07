# Checks on the laptop which instrument pairs separate with the same features as the board (features.py).
# Used as the motivation for the chosen classes in the report.

import csv
import random

import numpy as np
import soundfile as sf
from features import features
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Settings
DATA_DIR = "data/raw/medley_solos_db"
CLIPS_PER_INSTRUMENT = 100  # more clips = slower but more reliable
SAMPLE_RATE = 16000  # same sample rate as on the Arduino
INSTRUMENTS = [
    "clarinet",
    "dist_guitar",
    "female_singer",
    "flute",
    "piano",
    "tenor_sax",
    "trumpet",
    "violin",
]

# Fixed seed so every run gives the same result
random.seed(0)


# Read the list of all clips
rows = list(csv.DictReader(open(DATA_DIR + "/Medley-solos-DB_metadata.csv")))

# Build the table: one row of features per 1 second window
X, y, songs = [], [], []
for instrument_id in range(8):
    # Pick random clips of this instrument
    clips = [r for r in rows if int(r["instrument_id"]) == instrument_id]
    random.shuffle(clips)
    for clip in clips[:CLIPS_PER_INSTRUMENT]:
        path = f"{DATA_DIR}/Medley-solos-DB_{clip['subset']}-{instrument_id}_{clip['uuid4']}.wav"
        # Load the clip and convert it from 44.1 kHz to 16 kHz
        audio, rate = sf.read(path)
        audio = resample_poly(audio, SAMPLE_RATE, rate)
        # Cut the clip into 1 second windows (about 2 per clip)
        for start in range(0, len(audio) - SAMPLE_RATE + 1, SAMPLE_RATE):
            window = np.clip(audio[start : start + SAMPLE_RATE], -1, 1)
            X.append(features((window * 32767).astype(np.int16)))
            y.append(instrument_id)
            songs.append(clip["song_id"])
    print("loaded", INSTRUMENTS[instrument_id])
X, y, songs = np.array(X), np.array(y), np.array(songs)

# Use 30% of the songs for testing, so a song is never in both train and test
all_songs = list(set(songs))
random.shuffle(all_songs)
test_songs = set(all_songs[: int(0.3 * len(all_songs))])
is_test = np.array([s in test_songs for s in songs])

# Try every pair of instruments
results = []
for a in range(8):
    for b in range(a + 1, 8):
        # Keep only the windows of these two instruments
        pair = (y == a) | (y == b)
        train = pair & ~is_test
        test = pair & is_test

        # Scale the features, then train a simple classifier: is it instrument b?
        scaler = StandardScaler().fit(X[train])
        model = LogisticRegression(max_iter=1000)
        model.fit(scaler.transform(X[train]), y[train] == b)

        # Accuracy on windows from songs the model has never seen
        accuracy = model.score(scaler.transform(X[test]), y[test] == b)
        results.append((accuracy, INSTRUMENTS[a], INSTRUMENTS[b]))

print("\nPair accuracy, best first:")
for accuracy, a, b in sorted(results, reverse=True):
    print(f"  {accuracy * 100:5.1f}%  {a} vs {b}")
