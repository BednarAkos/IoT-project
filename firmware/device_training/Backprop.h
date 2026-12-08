#ifndef BACKPROP_H
#define BACKPROP_H

#include "Config.h"

// Stores all gradients calculated during backpropagation
struct Gradients
{
    // gradients for the input to hidden layer, size INPUT_SIZE x HIDDEN_SIZE
    float weightsInputHidden[INPUT_SIZE][HIDDEN_SIZE];

    // gradients for the hidden layer biases, size HIDDEN_SIZE
    float biasesHidden[HIDDEN_SIZE];

    // gradients for the hidden to output layer weights, size HIDDEN_SIZE x OUTPUT_SIZE
    float weightsHiddenOutput[HIDDEN_SIZE][OUTPUT_SIZE];

    // gradients for the output layer biases, size OUTPUT_SIZE
    float biasesOutput[OUTPUT_SIZE];
};

// Backpropagation

inline void backpropagate(
    const float input[INPUT_SIZE],
    const float hidden[HIDDEN_SIZE],
    const float probabilities[OUTPUT_SIZE],
    const float target[OUTPUT_SIZE],
    const float weightsHiddenOutput[HIDDEN_SIZE][OUTPUT_SIZE],

    Gradients &gradients)
{

    float outputDelta[OUTPUT_SIZE];
    float hiddenDelta[HIDDEN_SIZE];

    // 1. Output layer error

    for (int j = 0; j < OUTPUT_SIZE; j++)
    {
        outputDelta[j] = probabilities[j] - target[j];
    }

    // 2. Output layer gradients

    for (int i = 0; i < HIDDEN_SIZE; i++)
    {

        for (int j = 0; j < OUTPUT_SIZE; j++)
        { // gradient is computed as the product of the hidden activation
            // and the output delta
            gradients.weightsHiddenOutput[i][j] = hidden[i] * outputDelta[j];
        }
    }

    for (int j = 0; j < OUTPUT_SIZE; j++)
    {
        // gradient for the output layer bias is simply the output delta
        // as it would be multiplied by 1
        gradients.biasesOutput[j] = outputDelta[j];
    }

    // 3. Hidden layer error (it is a gradient too)

    for (int i = 0; i < HIDDEN_SIZE; i++) // go through each hidden neuron
    {
        // compute the error for the hidden layer neuron i
        float error = 0.0f;

        for (int j = 0; j < OUTPUT_SIZE; j++) // go through each output for a given hidden neuron
        {
            // error of the link is the product of the weight and the error from the output neuron
            // error of the node is the sum of the errors of all its outgoing links
            error += weightsHiddenOutput[i][j] * outputDelta[j];
        }

        // ReLU derivative calculation for the final hidden node error
        hiddenDelta[i] = (hidden[i] > 0.0f) ? error : 0.0f;
    }

    // 4. Input-to-hidden gradients

    for (int i = 0; i < INPUT_SIZE; i++) // go through each input neuron
    {
        for (int j = 0; j < HIDDEN_SIZE; j++) // go through every outgoing link from a given input node
        {                                     // the gradient on a link is the product of the weight of the link
            // and the target node's error
            gradients.weightsInputHidden[i][j] = input[i] * hiddenDelta[j];
        }
    }

    for (int j = 0; j < HIDDEN_SIZE; j++)
    { // same as before the multiplication is simplified
        gradients.biasesHidden[j] = hiddenDelta[j];
    }
}

#endif // BACKPROP_H
