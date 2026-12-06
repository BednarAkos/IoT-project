# Data

## Dataset: Medley-solos-DB v1.2

Solo instrument recordings, one instrument per clip. 21,571 clips, WAV, mono,
44.1 kHz, 2972 ms each. License CC BY 4.0.
https://zenodo.org/records/3464194

Files: Medley-solos-DB_SUBSET-INSTRUMENTID_UUID.wav, plus Medley-solos-DB_metadata.csv
(subset, instrument, instrument_id, song_id, uuid4).

## Clips per instrument

| id  | instrument                | training | validation |  test |
| --- | ------------------------- | -------: | ---------: | ----: |
| 0   | clarinet                  |      251 |        328 |   732 |
| 1   | distorted electric guitar |      404 |        495 |   955 |
| 2   | female singer             |      318 |        284 | 1,142 |
| 3   | flute                     |      155 |        233 | 3,167 |
| 4   | piano                     |    2,401 |      1,022 | 2,609 |
| 5   | tenor saxophone           |      123 |         29 |   325 |
| 6   | trumpet                   |      149 |         72 |   406 |
| 7   | violin                    |    2,040 |      1,031 | 2,900 |

## Download

Get Medley-solos-DB.tar.gz and the metadata CSV from the Zenodo link (archive md5:
f5facf398793ef5c1f80c013afdf3e5f) and extract both into data/raw/medley_solos_db/.

## Board split

Two instruments, one per board, plus an "other" class (speech and noise).
Classes: 0 = piano, 1 = distorted guitar, 2 = other (stored as one-hot, see step 2).
Pair separation from python/feature_check.py: results/feature_check.txt.

- Board A: piano + other
- Board B: distorted guitar + other
- Shared test set: piano, distorted guitar and other

## Other class: Speech Commands v0.02

1 s spoken words (16 kHz) plus long background noise recordings.
http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz (2.4 GB).
Extract into data/raw/speech_commands/.

## Folders

- raw/medley_solos_db/: original Medley audio and metadata (not tracked by git)
- raw/speech_commands/: Speech Commands (not tracked by git)
- processed/small_dataset/: 1 s, 16 kHz, int16 windows made by
  python/make_small_dataset.py (not tracked by git)
- processed/: per-board splits and shared test set (not tracked by git)

## Step 1: small dataset (python/make_small_dataset.py)

1. Keep 4 instruments: distorted guitar, flute, piano, trumpet.
2. At most 1,000 random clips per instrument (fixed seed). Trumpet keeps all 627. 3,627 clips in total.
3. Resample from 44.1 kHz to 16 kHz, the rate of the Arduino microphone. This keeps
   frequencies up to 8 kHz.
4. Store as 16-bit integers instead of 32-bit floats (half the size).
5. Cut each 2.97 s clip into two 1 s files. The last 0.97 s is dropped.
6. metadata.csv lists each file with instrument, song_id and the original Medley subset.
   No song is in more than one subset.

Result: 7,254 files of 32 KB each (16,000 samples x 2 bytes).

## Step 2: board sets (python/prepare_data.py)

Run from the IoT-project folder: `python python/prepare_data.py`. Writes to data/processed/:

| file        | piano | guitar | other | piano and guitar from |
| ----------- | ----: | -----: | ----: | --------------------- |
| board_A.npz |   150 |      0 |   150 | Medley training       |
| board_B.npz |     0 |    150 |   150 | Medley training       |
| val.npz     |    50 |     50 |    50 | Medley validation     |
| test.npz    |   100 |    100 |   100 | Medley test           |

Each file has X (clips, int16, shape n x 16000), y (one-hot labels, uint8, shape n x 3)
and files (where each clip comes from, e.g. `running_tap.wav#12` = second 12 of that
recording).

Labels are one-hot, in the order piano, guitar, other: piano = [1, 0, 0],
guitar = [0, 1, 0], other = [0, 0, 1]. The loss on the board needs this vector.
To get the class number back (for accuracy or sklearn): `np.argmax(y, axis=1)`.

How the clips are picked:

- Silent windows are skipped (RMS below 0.003, about 2-4% of the instrument windows).
- Windows are taken one per song in turn, so every song is used about equally. This
  matters for guitar: its training windows come from only 10 songs.
- The validation set is separate from the 150 training windows: different songs,
  different speakers, different noise recording. It is for tuning (learning rate,
  epochs, number of features). The test set is only used once, for the final result.
- A fixed seed and sorted file lists give the same clips on every laptop and every run,
  as long as everyone has the same input data.

### The other class

70% spoken words and 30% background noise.

- Words: Speech Commands has its own validation and test lists, which never put the
  same speaker in two lists. Board A and B get different halves of the training words.
- Noise: the `_background_noise_` folder has 6 recordings of about 1 minute. Each one
  is cut into 1 s windows and goes to one set only, so the test set has a noise the
  model has never heard.

| recording        | sounds like                           | goes to |
| ---------------- | ------------------------------------- | ------- |
| doing_the_dishes | plates, water, kitchen                | board A |
| dude_miaowing    | a person miaowing, mostly silence     | board A |
| exercise_bike    | steady mechanical whirring            | board B |
| pink_noise       | hiss, stronger at low pitch (rain)    | board B |
| white_noise      | hiss, equal at all pitches (static)   | val     |
| running_tap      | water from a tap                      | test    |

Without noise the model would learn that other = speech, and would call a fan or a tap
an instrument. The noise is only 6 kinds of sound: if the live demo confuses clapping
or typing with an instrument, more noise data (e.g. ESC-50) is the fix.

## Step 3: features (python/features.py)

`features(clip)` turns one 1 s clip into 32 numbers. The Arduino does exactly the same.

1. **Frames.** Cut the 16,000 samples into 61 frames of 512 samples (32 ms), each starting
   256 samples after the previous one. The sound changes during a second, so we look at
   short slices.
2. **Hann window.** Multiply each frame by a bell-shaped curve that fades the edges to
   zero. Cutting a frame abruptly would add fake clicks, which show up as false
   frequencies.
3. **FFT.** Turns each frame into 257 numbers: how strong each frequency is, from 0 to
   8 kHz in steps of 31.25 Hz. Squared, this is the power.
4. **Mel bands.** Group the 257 values into 32 bands. We hear pitch in ratios: 100 to
   200 Hz is a big jump (an octave), 5,000 to 5,100 Hz is barely audible. The mel scale
   is a pitch scale where equal steps sound equally far apart (about linear below 1 kHz,
   logarithmic above). The 32 bands are evenly spaced on it, from 40 Hz to 8 kHz, so
   they are narrow at low pitch (lowest: about 40-160 Hz, 4 FFT values) and wide at high
   pitch (highest: 39 FFT values). Each band is a triangle that overlaps its neighbours,
   so a note on a band edge does not jump from one band to the next.
5. **Log.** We also hear loudness in ratios (that is why decibels are logarithmic). The
   log keeps huge and tiny energies in a usable range.
6. **Average over time.** The mean of each band over the 61 frames: the typical
   spectrum shape of that second.
7. **Remove volume.** A louder sound adds the same amount to every band after the log,
   so we subtract the mean of the 32 values. Only the shape is left: a clip played 10x
   quieter gives the same features.

What the shape shows: piano has its energy in the low and mid bands, distorted guitar
spreads far into the high bands (clipping adds many harmonics), speech has a bump
around 300 Hz to 3 kHz, noise is fairly flat.

Why short frames and mel bands: a single 16,000-point FFT does not fit the Arduino RAM
and cannot run while audio streams in. With 512-point frames, bands spaced evenly on a
log scale (as in feature_check.py) would leave the lowest ones with zero or one FFT
value. Mel bands always contain at least 4.

`features(clip, with_std=True)` adds 32 more values: how much each band changes over
time (a piano note fades, a distorted guitar stays steady).

## Feature check (python/check_features.py)

Logistic regression on the laptop, trained on board A + B, tested on the validation
set. This only checks that the features carry enough information. It is not our model:
the real model is a small neural network trained on the Arduino, each board on its own
data, then averaged.

| features | validation accuracy | piano | guitar | other  |
| -------- | ------------------: | ----: | -----: | -----: |
| 32       |               92.7% | 44/50 |  47/50 |  48/50 |
| 64       |               93.3% | 44/50 |  49/50 |  47/50 |

64 features give one more correct clip out of 150, so we use 32. The main error is
piano predicted as other (4 clips).
