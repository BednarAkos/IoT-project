# Builds a small copy of the dataset (4 instruments, 16 kHz, 1 second files).

import csv
import os
import random

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# Settings
RAW_DIR = "data/raw/medley_solos_db"
OUT_DIR = "data/processed/small_dataset"
SAMPLE_RATE = 16000  # same sample rate as on the Arduino
WINDOW_SAMPLES = 16000  # 1 second
WINDOWS_PER_CLIP = 2  # each 3 second clip gives 2 files of 1 second
MAX_CLIPS_PER_INSTRUMENT = 1000
INSTRUMENTS = {1: "dist_guitar", 3: "flute", 4: "piano", 6: "trumpet"}  # id: name

# Fixed seed so everyone gets the same random choice of clips
random.seed(0)

os.makedirs(OUT_DIR + "/audio", exist_ok=True)

# Read the list of all clips
rows = list(csv.DictReader(open(RAW_DIR + "/Medley-solos-DB_metadata.csv")))

out_rows = []
for instrument_id, name in INSTRUMENTS.items():
    # Pick random clips of this instrument (at most MAX_CLIPS_PER_INSTRUMENT)
    clips = [r for r in rows if int(r["instrument_id"]) == instrument_id]
    random.shuffle(clips)
    for clip in clips[:MAX_CLIPS_PER_INSTRUMENT]:
        # Load the clip and convert it from 44.1 kHz to 16 kHz
        path = f"{RAW_DIR}/Medley-solos-DB_{clip['subset']}-{instrument_id}_{clip['uuid4']}.wav"
        audio, rate = sf.read(path)
        audio = resample_poly(audio, SAMPLE_RATE, rate)
        audio = np.clip(audio, -1, 1)

        # Save the first seconds as separate 1 second files (16-bit, mono)
        for k in range(WINDOWS_PER_CLIP):
            window = audio[k * WINDOW_SAMPLES : (k + 1) * WINDOW_SAMPLES]
            file_name = f"{name}_{clip['uuid4']}_{k}.wav"
            sf.write(
                f"{OUT_DIR}/audio/{file_name}", window, SAMPLE_RATE, subtype="PCM_16"
            )
            out_rows.append(
                [file_name, instrument_id, name, clip["song_id"], clip["subset"]]
            )
    print("done", name)

# Save the list of files (song_id is needed to split train and test by song)
with open(OUT_DIR + "/metadata.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["file", "instrument_id", "instrument", "song_id", "original_subset"]
    )
    writer.writerows(out_rows)

print("files created:", len(out_rows))
