// Computes the 32 features of a 1 s clip (16 kHz), the same way as python/features.py.
//
// Use:
//   features_init();            once, in setup()
//   features_reset();           before each clip
//   features_add(samples, n);   as often as needed, with pieces of any size
//   features_get(out);          after the whole clip, out has 32 values

#ifndef FEATURES_H
#define FEATURES_H

#include <stdint.h>

#define N_FFT 512   // samples per frame (32 ms)
#define HOP 256     // step between frames
#define N_MEL 32    // number of mel bands = number of features

void features_init();
void features_reset();
void features_add(const int16_t* samples, int n);
void features_get(float* out);

#endif
