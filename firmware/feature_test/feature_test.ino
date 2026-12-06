// Test of the feature code: receives 1 s clips over serial and prints their 32 features,
// so they can be compared with python/features.py (run python/compare_board.py).
//
// Packet from the laptop: 0xA5 0x5A 'F', number of samples (uint16), samples (int16).
// Reply: FEAT f0 f1 ... f31 time_us   (time_us = time spent computing, in microseconds)

#include "features.h"

#define PIECE 256  // samples read from serial at a time

int16_t piece[PIECE];

void setup() {
  Serial.begin(115200);
  while (!Serial);
  features_init();
  Serial.println("LOG feature test ready");
}

bool read_bytes(uint8_t* buffer, int n) {
  return Serial.readBytes((char*)buffer, n) == n;
}

void loop() {
  // Wait for the first byte of a packet
  if (Serial.available() == 0) return;
  if (Serial.read() != 0xA5) return;

  uint8_t header[4];
  if (!read_bytes(header, 4) || header[0] != 0x5A || header[1] != 'F') {
    Serial.println("ERR header");
    return;
  }
  int n = header[2] | (header[3] << 8);

  // Read the clip piece by piece and compute the features on the way
  features_reset();
  unsigned long busy = 0;
  int done = 0;
  while (done < n) {
    int count = min(PIECE, n - done);
    if (!read_bytes((uint8_t*)piece, count * 2)) {
      Serial.println("ERR timeout");
      return;
    }
    unsigned long start = micros();
    features_add(piece, count);
    busy += micros() - start;
    done += count;
  }

  float out[N_MEL];
  unsigned long start = micros();
  features_get(out);
  busy += micros() - start;

  Serial.print("FEAT");
  for (int m = 0; m < N_MEL; m++) {
    Serial.print(" ");
    Serial.print(out[m], 6);
  }
  Serial.print(" ");
  Serial.println(busy);
}
