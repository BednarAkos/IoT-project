
#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "Config.h"
#include "Forprop.h"
#include "Loss.h"
#include "Backprop.h"
#include "Optimizer.h"

class NeuralNetwork {

public:

    // Constructor: prepares the network object.
    NeuralNetwork();

    // Assign initial values to all network weights and biases.
    void initialize();

    // Calculate the output probabilities for a given input.
    // Does not modify the network parameters.
    void predict(
        const float input[INPUT_SIZE],
        float output[OUTPUT_SIZE]
    ) const;

    // Train the network using one input sample and its target.
    // Returns the loss calculated before the parameter update.
    float trainSample(
        const float input[INPUT_SIZE],
        const float target[OUTPUT_SIZE]
    );

private: // they cannot be accessed from outside the class directly.
         // they can be only updated through the class's own methods (public or private).

    // Parameters connecting the input layer to the hidden layer.
    float weightsInputHidden_[INPUT_SIZE][HIDDEN_SIZE];
    float biasesHidden_[HIDDEN_SIZE];

    // Parameters connecting the hidden layer to the output layer.
    float weightsHiddenOutput_[HIDDEN_SIZE][OUTPUT_SIZE];
    float biasesOutput_[OUTPUT_SIZE];

    // Performs the complete forward propagation.
    // Returns hidden activations and output probabilities.
    void forward(
        const float input[INPUT_SIZE],
        float hidden[HIDDEN_SIZE], // stores the activations of the hidden layer nodes
        float probabilities[OUTPUT_SIZE] // stores the output probabilities after the softmax
    ) const;

};




#endif
