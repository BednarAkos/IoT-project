#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "Config.h"
#include "Backprop.h"

// Stochastic Gradient Descent (SGD)
inline void SGD(
    float weightsInputHidden[INPUT_SIZE][HIDDEN_SIZE],
    float biasesHidden[HIDDEN_SIZE],
    float weightsHiddenOutput[HIDDEN_SIZE][OUTPUT_SIZE],
    float biasesOutput[OUTPUT_SIZE],
    const Gradients &gradients)
{

    // 1. Update input-to-hidden weights
    for (int i = 0; i < INPUT_SIZE; i++) // go through each input node
    {
        for (int j = 0; j < HIDDEN_SIZE; j++) // update eache weight coming out from a given input node to the hidden layer
        {                                     // the update formula is weight = weight - learning_rate * gradient
            weightsInputHidden[i][j] -= LEARNING_RATE * gradients.weightsInputHidden[i][j];
        }
    }

    // 2. Update hidden layer biases
    for (int j = 0; j < HIDDEN_SIZE; j++) // go through all hidden layer nodes
    {                                     // update each hidden layer bias using the gradient
        biasesHidden[j] -= LEARNING_RATE * gradients.biasesHidden[j];
    }

    // 3. Update hidden-to-output weights
    for (int i = 0; i < HIDDEN_SIZE; i++) // go through each hidden layer node
    {
        for (int j = 0; j < OUTPUT_SIZE; j++) // go through each outgoing link and corresponding weight from a given node
        {                                     // the update formula is weight = weight - learning_rate * gradient
            weightsHiddenOutput[i][j] -= LEARNING_RATE * gradients.weightsHiddenOutput[i][j];
        }
    }

    // 4. Update output layer biases
    for (int j = 0; j < OUTPUT_SIZE; j++) // go through each output layer node
    {                                     // update each output layer bias using the gradient
        biasesOutput[j] -= LEARNING_RATE * gradients.biasesOutput[j];
    }
}

#endif // OPTIMIZER_H
