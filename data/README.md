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

Two instruments, one per board, plus an "other" class (noise and speech).
Chosen with python/feature_check.py (piano vs trumpet separates at 100%).

- Board A: piano + other
- Board B: trumpet + other
- Optional extension (5 classes): distorted guitar and flute
- Shared test set: piano, trumpet and other

## Folders

- raw/: original audio and metadata (not tracked by git)
- processed/: per-board splits and shared test set (not tracked by git)
