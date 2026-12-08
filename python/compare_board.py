# Sends validation clips to the Arduino (firmware/feature_test) and compares the
# 32 features it computes with python/features.py. They should differ by less than 0.01.
# Run from the IoT-project folder: python python/compare_board.py COM5
# (close the Arduino Serial Monitor first, only one program can use the port)

import struct
import sys
import time

import numpy as np
import serial

from features import features

N_CLIPS = 10

ser = serial.Serial(sys.argv[1], 115200, timeout=10)
time.sleep(1)
ser.reset_input_buffer()

val = np.load("data/processed/val.npz")

worst = 0
for i in range(N_CLIPS):
    x = val["X"][i]
    start = time.time()
    ser.write(b"\xA5\x5A" + b"F" + struct.pack("<H", len(x)) + x.astype("<i2").tobytes())

    line = ser.readline().decode().strip()
    while line.startswith("LOG"):
        line = ser.readline().decode().strip()
    parts = line.split()
    if not parts or parts[0] != "FEAT":
        print("clip", i, "board replied:", line)
        continue

    board = np.array(parts[1:33], dtype=float)
    board_us = int(parts[33])
    diff = np.max(np.abs(board - features(x)))
    worst = max(worst, diff)
    print(f"clip {i}: max difference {diff:.5f}, board compute {board_us / 1000:.1f} ms, "
          f"total {time.time() - start:.2f} s")

print(f"\nworst difference: {worst:.5f} (must be below 0.01)")
