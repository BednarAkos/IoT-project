
#ifndef TRAINING_DATA_MODE_2_H
#define TRAINING_DATA_MODE_2_H

#include <stdint.h>

// Feature and class dimensions
#define N_FEATURES 32
#define N_CLASSES 3


// Maximum number of training samples that we want to be stored in RAM
#define MAX_TRAINING_SAMPLES 600 
#define MAX_TEST_SAMPLES 150

// -----------------------------------------------------------------------------
// Normalization parameters
// These are identical to those in training_data.h.
// They are constant and should reside in flash memory.
// -----------------------------------------------------------------------------

const float FEATURE_MEAN[N_FEATURES] = {
    1.342239f, 2.111457f, 2.337618f, 2.024316f,
    2.039330f, 1.970803f, 1.991160f, 1.743444f,
    1.525674f, 1.415055f, 1.221854f, 1.091773f,
    0.954614f, 0.789961f, 0.610810f, 0.451440f,
    0.373593f, 0.129149f, 0.150991f, -0.170382f,
    -0.436072f, -0.596859f, -0.813645f, -1.104451f,
    -1.365270f, -1.695277f, -2.034201f, -2.414150f,
    -2.689866f, -2.995386f, -3.564164f, -4.395558f
};

const float FEATURE_STD[N_FEATURES] = {
    2.360309f, 1.953904f, 1.848260f, 2.056736f,
    1.993389f, 1.820598f, 1.650762f, 1.610388f,
    1.494878f, 1.490215f, 1.360016f, 1.305229f,
    1.349104f, 1.263213f, 1.137976f, 1.188191f,
    1.077824f, 0.987863f, 1.158946f, 1.023265f,
    1.108338f, 1.316810f, 1.522343f, 1.626937f,
    1.740177f, 1.892706f, 1.951355f, 2.053542f,
    2.077834f, 2.219055f, 2.421999f, 2.595436f
};

// -----------------------------------------------------------------------------
// Runtime training dataset
// These arrays are allocated in SRAM and filled during execution.
// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
// Training dataset
// -----------------------------------------------------------------------------


float TRAIN_X[MAX_TRAINING_SAMPLES][N_FEATURES];

uint8_t TRAIN_Y[MAX_TRAINING_SAMPLES][N_CLASSES];

// Actual number of samples received so far.
// This is incremented as new samples are successfully processed.
uint16_t N_TRAIN = 0;
// -----------------------------------------------------------------------------
// Test dataset
// -----------------------------------------------------------------------------

float TEST_X[MAX_TEST_SAMPLES][N_FEATURES] = {};

uint8_t TEST_Y[MAX_TEST_SAMPLES][N_CLASSES] = {};

uint16_t N_TEST = 0;
#endif
