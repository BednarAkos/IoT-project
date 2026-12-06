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
Labels: 0 = piano, 1 = distorted guitar, 2 = other.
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
