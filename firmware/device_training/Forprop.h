
#ifndef FORPROP_H
#define FORPROP_H

#include "Config.h"
#include <math.h>

//--------------------------------------------------
// Hidden layer: Dense + ReLU
//--------------------------------------------------

inline void forwardHiddenLayer(
    const float input[INPUT_SIZE],
    // matrix for the fully connected layer input to hidden
    const float weights[INPUT_SIZE][HIDDEN_SIZE], 
    // vector for the biases of the hidden layer
    const float biases[HIDDEN_SIZE],
    float output[HIDDEN_SIZE]
) 
{
    for (int j = 0; j < HIDDEN_SIZE; j++) 
    {

        float sum = biases[j]; // start summation with biases

        for (int i = 0; i < INPUT_SIZE; i++) 
        {
            sum += input[i] * weights[i][j]; // accumulate weighted input
        }

        // ReLU activation
        output[j] = (sum > 0.0f) ? sum : 0.0f; // apply ReLU activation
    }
}

//--------------------------------------------------
// Output layer: Dense (without activation)
//--------------------------------------------------

inline void forwardOutputLayer(
    const float input[HIDDEN_SIZE],
    const float weights[HIDDEN_SIZE][OUTPUT_SIZE],
    const float biases[OUTPUT_SIZE],
    float logits[OUTPUT_SIZE]
) {
    for (int j = 0; j < OUTPUT_SIZE; j++) {

        float sum = biases[j]; // start summation with biases for the output layer

        for (int i = 0; i < HIDDEN_SIZE; i++) {
            sum += input[i] * weights[i][j]; // accumulate weighted input for the output layer
        }

        logits[j] = sum; // no activation as it is handled by the softmax layer
    }
}

//--------------------------------------------------
// Softmax activation
//--------------------------------------------------

inline void softmax(
    const float logits[OUTPUT_SIZE],
    float probabilities[OUTPUT_SIZE]
) {
    // Find maximum logit for numerical stability
    float maxLogit = logits[0];

    for (int i = 1; i < OUTPUT_SIZE; i++) 
    {
        if (logits[i] > maxLogit) {
            maxLogit = logits[i];
        }
    }

    // Calculate exponentials
    float sum = 0.0f;

    for (int i = 0; i < OUTPUT_SIZE; i++)
    {
        probabilities[i] = expf(logits[i] - maxLogit);
        sum += probabilities[i];
    }

    // Normalize probabilities
    for (int i = 0; i < OUTPUT_SIZE; i++)
    {
        probabilities[i] /= sum;
    }
}

#endif // FORPROP_H
