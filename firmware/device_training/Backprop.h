
#ifndef BACKPROP_H
#define BACKPROP_H

#include "Config.h"

// Stores all gradients calculated during backpropagation
struct Gradients 
{
    float weightsInputHidden[INPUT_SIZE][HIDDEN_SIZE];
    float biasesHidden[HIDDEN_SIZE];
    float weightsHiddenOutput[HIDDEN_SIZE][OUTPUT_SIZE];
    float biasesOutput[OUTPUT_SIZE];
};

//--------------------------------------------------
// Backpropagation
//--------------------------------------------------

inline void backpropagate(
    const float input[INPUT_SIZE],
    const float hidden[HIDDEN_SIZE],
    const float probabilities[OUTPUT_SIZE],
    const float target[OUTPUT_SIZE],

    const float weightsHiddenOutput[HIDDEN_SIZE][OUTPUT_SIZE],

    Gradients& gradients
)
 {

    float outputDelta[OUTPUT_SIZE];
    float hiddenDelta[HIDDEN_SIZE];

    //--------------------------------------------------
    // 1. Output layer error
    //--------------------------------------------------

    for (int j = 0; j < OUTPUT_SIZE; j++) {
        outputDelta[j] = probabilities[j] - target[j];
    }

    //--------------------------------------------------
    // 2. Output layer gradients
    //--------------------------------------------------

    for (int i = 0; i < HIDDEN_SIZE; i++) {

        for (int j = 0; j < OUTPUT_SIZE; j++) {

            gradients.weightsHiddenOutput[i][j] =
                hidden[i] * outputDelta[j];
        }
    }

    for (int j = 0; j < OUTPUT_SIZE; j++) {
        gradients.biasesOutput[j] = outputDelta[j];
    }

    //--------------------------------------------------
    // 3. Hidden layer error
    //--------------------------------------------------

    for (int i = 0; i < HIDDEN_SIZE; i++) {

        float error = 0.0f;

        for (int j = 0; j < OUTPUT_SIZE; j++) {

            error += weightsHiddenOutput[i][j] *
                     outputDelta[j];
        }

        // ReLU derivative
        hiddenDelta[i] = (hidden[i] > 0.0f) ? error : 0.0f;
    }

    //--------------------------------------------------
    // 4. Input-to-hidden gradients
    //--------------------------------------------------

    for (int i = 0; i < INPUT_SIZE; i++) {

        for (int j = 0; j < HIDDEN_SIZE; j++) {

            gradients.weightsInputHidden[i][j] =
                input[i] * hiddenDelta[j];
        }
    }

    for (int j = 0; j < HIDDEN_SIZE; j++) {
        gradients.biasesHidden[j] = hiddenDelta[j];
    }
}

#endif // BACKPROP_H
