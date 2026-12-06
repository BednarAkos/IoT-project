<!-- Describes the datasets used in this project and where the files must be placed. -->

# Data

## Dataset: Medley-solos-DB v1.2

Solo instrument recordings, one instrument per clip. 21,571 clips, WAV, mono,
44.1 kHz, 32-bit float, 2972 ms each (about 512 KB per clip). License CC BY 4.0.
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

## Download (full dataset)

Get Medley-solos-DB.tar.gz and the metadata CSV from the Zenodo link (archive md5:
f5facf398793ef5c1f80c013afdf3e5f) and extract both into data/raw/medley_solos_db/.
The archive is about 8 GB, so most of the team uses the small dataset below instead.

## Small dataset (used by all scripts)

A much smaller copy of the audio, made once with python/make_small_dataset.py.
About 230 MB instead of 8.6 GB (roughly 40 times smaller).

What was done to make it smaller:

1. Kept 4 of the 8 instruments: distorted guitar, flute, piano, trumpet.
2. At most 1,000 random clips per instrument (fixed seed). Trumpet has only 627.
3. Sample rate 44.1 kHz to 16 kHz (same as the Arduino microphone, keeps up to 8 kHz).
4. 32-bit float to 16-bit integer, mono.
5. Each 3 s clip becomes two separate 1 s files (the last 0.97 s is dropped).
6. New metadata.csv with the instrument and song_id of every file.

Result: 3,627 clips, 7,254 files of 1 s (16,000 samples, about 32 KB each).
The two files of one clip share the same song_id, so always split train and test by song_id.

Layout:

- data/processed/small_dataset/audio/: the wav files, named instrument_uuid_k.wav
- data/processed/small_dataset/metadata.csv: file, instrument_id, instrument, song_id, original_subset

## Board split

Two instruments, one per board, plus an "other" class (noise and speech).
How well pairs separate: python/feature_check.py

- Board A: piano + other
- Board B: distorted guitar + other
- Optional extension (5 classes): flute and trumpet
- Shared test set: piano, distorted guitar and other

## Folders

- raw/: original audio and metadata (not tracked by git)
- processed/: small dataset, per-board splits and shared test set (not tracked by git)
