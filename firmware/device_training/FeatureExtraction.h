#ifndef FEATURE_EXTRACTION_H
#define FEATURE_EXTRACTION_H

// The 32 features of a 1 s clip (16 kHz), the same as python/features.py.
// The computation is in features.cpp (with the mel filters from mel_filters.h,
// made by python/export_mel_filters.py). This file only gives it a simple interface.
//
// Whole clip at once (Mode 1, or a recorded clip):
//   FeatureExtraction::extractFeatures(audio, features);
//
// Piece by piece while the microphone records (Mode 2):
//   FeatureExtraction::begin();                 before each clip
//   FeatureExtraction::addSamples(samples, n);  every time the microphone gives new samples
//   FeatureExtraction::getFeatures(features);   after 16000 samples

#include <stdint.h>

#include "features.h"

namespace FeatureExtraction {

    static const int SAMPLE_RATE = 16000;   // microphone sampling rate
    static const int AUDIO_LENGTH = 16000;  // 1 second of audio
    static const int NUM_MEL = N_MEL;       // 32 features

    static bool initialized = false;

    // Start a new clip
    static void begin()
    {
        if (!initialized)
        {
            features_init();  // Hann window and FFT tables, only once
            initialized = true;
        }
        features_reset();
    }

    // Add new samples (any number) to the current clip
    static void addSamples(const int16_t* samples, int count)
    {
        features_add(samples, count);
    }

    // The 32 features of the samples added since begin()
    static void getFeatures(float features[NUM_MEL])
    {
        features_get(features);
    }

    // Input:  16000 signed 16-bit PCM samples
    // Output: 32 features
    static void extractFeatures(const int16_t audio[AUDIO_LENGTH], float features[NUM_MEL])
    {
        begin();
        addSamples(audio, AUDIO_LENGTH);
        getFeatures(features);
    }

}

#endif
