# Checks on the laptop which instrument pairs separate with simple band-energy features.

import csv
import random

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Settings
DATA_DIR = "data/raw/medley_solos_db"
CLIPS_PER_INSTRUMENT = 100  # more clips = slower but more reliable
SAMPLE_RATE = 16000  # same sample rate as on the Arduino
N_BANDS = 32  # number of features per 1 second window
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

random.seed(0)  # fixed seed so results are reproducible


def get_features(window):
    # Power spectrum of the window (Hann window avoids edge effects)
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window)))) ** 2
    freqs = np.fft.rfftfreq(len(window), 1 / SAMPLE_RATE)

    # Band edges spaced evenly on a log scale, 100 Hz to 7500 Hz
    edges = np.geomspace(100, 7500, N_BANDS + 1)

    # One feature per band: log of the energy inside the band
    features = []
    for i in range(N_BANDS):
        in_band = (freqs >= edges[i]) & (freqs < edges[i + 1])
        features.append(np.log10(spectrum[in_band].sum() + 1e-10))
    features = np.array(features)

    # Subtract the mean so loudness does not matter, only the spectrum shape
    return features - features.mean()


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
            X.append(get_features(audio[start : start + SAMPLE_RATE]))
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

# Print the pairs, best first
print("\nPair accuracy, best first:")
for accuracy, a, b in sorted(results, reverse=True):
    print(f"  {accuracy * 100:5.1f}%  {a} vs {b}")
