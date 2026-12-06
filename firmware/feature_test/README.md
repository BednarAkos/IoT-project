# Feature test

C version of python/features.py for the Arduino, and a sketch to check that the board
computes the same 32 features as Python.

## Files

- features.h / features.cpp: the 32 features of a 1 s clip at 16 kHz. Audio can be given
  in pieces of any size (serial or microphone). About 10 KB of RAM, no extra library.
- mel_filters.h: the 32 mel triangles, made by python/export_mel_filters.py. Do not edit
  by hand: change python/features.py and run the script again.
- feature_test.ino: receives clips over serial and replies with their features.

## Serial format

Laptop to board: `0xA5 0x5A 'F'`, number of samples (uint16, little endian), then the
samples (int16, little endian).

Board to laptop: one line `FEAT f0 f1 ... f31 time_us`, where time_us is the time spent
computing the features, in microseconds. Errors start with `ERR`, other messages with `LOG`.

## Test on the board

You need data/processed/val.npz (from python/prepare_data.py or the shared zip) and
pyserial (`pip install -r requirements.txt`).

1. Arduino IDE: open firmware/feature_test/feature_test.ino, select the board
   "Arduino Nano 33 BLE" and its port, and upload.
2. Close the Serial Monitor (only one program can use the port).
3. From the IoT-project folder run, with the port of your board:

   ```
   python python/compare_board.py COM5
   ```

4. It sends 10 validation clips and prints, for each one, the largest difference
   between board and Python, the compute time on the board and the total time.

Passed when:

- worst difference below 0.01
- compute time per clip well below 200 ms (otherwise the live microphone cannot keep up)

Write the times in the results, they go in the report.

If the board replies `ERR timeout`, the clip did not arrive in time: check the port and
that nothing else is reading it. If the differences are large, check that mel_filters.h
was made from the current python/features.py.

## Already checked on the laptop

features.cpp compiled on the laptop and run on all 150 validation clips, fed in pieces of
odd sizes: largest difference from Python 0.000011.
