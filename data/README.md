# Data

## Source

Medley-solos-DB v1.2 (Lostanlen, Cella, Bittner, Essid). Solo instrument clips,
about 3 s, 44.1 kHz mono, license CC BY 4.0.
https://zenodo.org/records/3464194
Cite: Lostanlen and Cella, "Deep Convolutional Networks in the Pitch Spiral for
Musical Instrument Recognition", ISMIR 2016.

## Download

Download Medley-solos-DB.tar.gz and Medley-solos-DB_metadata.csv from the Zenodo link,
check the md5 (f5facf398793ef5c1f80c013afdf3e5f), and extract into data/raw/medley_solos_db/.

## Classes and board split

- Board A: piano, distorted electric guitar (for example)
- Board B: violin, trumpet (for example)
- Shared test set: all four classes, from the official test subset

## Processing

Run python/prepare_data.py. It resamples to 16 kHz mono, cuts 1 s windows,
and writes the per-board splits and the test set to data/processed/.

## Folders

- raw/: original audio (not tracked by git)
- processed/: per-board splits and shared test set (not tracked by git)
