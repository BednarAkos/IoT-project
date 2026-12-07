
#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "Config.h"
#include "Forprop.h"
#include "Loss.h"
#include "Backprop.h"
#include "Optimizer.h"
#include <cstdlib> // for rand() and RAND_MAX
#include <ctime>   // for seeding the random number generator
#include <cmath> // for mathematical functions like exp() used in softmax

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


//----------------------
// Implementing the functions declared in the NeuralNetwork class

inline void NeuralNetwork::forward(
    const float input[INPUT_SIZE],
    float hidden[HIDDEN_SIZE],
    float probabilities[OUTPUT_SIZE]
) const
{
    // 1. Calculate hidden layer activations using Dense + ReLU
    forwardHiddenLayer(
        input,
        weightsInputHidden_,
        biasesHidden_,
        hidden
    );

    // 2. Calculate output logits using the hidden activations
    float logits[OUTPUT_SIZE];

    forwardOutputLayer(
        hidden,
        weightsHiddenOutput_,
        biasesOutput_,
        logits
    );

    // 3. Convert output logits into probabilities
    softmax(logits, probabilities);
}
// Constructor implementation
inline NeuralNetwork::NeuralNetwork()
{// initialize the network parameters 
    initialize();
}

// Initialization implementation
inline void NeuralNetwork::initialize()
{
    float limit = 0.1f; // small random initialization limit

    for (int i = 0; i < INPUT_SIZE; i++) // iterate over each input node
    {
        for (int j = 0; j < HIDDEN_SIZE; j++) //for the input node i to each hidden node j
        {// Initialize the weight_ij with a small random value 
            // within the range [-limit, limit]
            weightsInputHidden_[i][j] = (static_cast<float>(rand()) / RAND_MAX) * 2 * limit - limit;
        }
    }

    for (int i = 0; i < HIDDEN_SIZE; i++) // iterate over each hidden node
    {   // initialize the bias for hidden node i to a small random value
        biasesHidden_[i] = (static_cast<float>(rand()) / RAND_MAX) * 2 * limit - limit; 
    }

    for (int i = 0; i < HIDDEN_SIZE; i++) // iterate over each hidden node 
    {
        for (int j = 0; j < OUTPUT_SIZE; j++) // for the hidden node i to each output node j
        {   // Initialize the weight from hidden node i to output node j
            // with a small random value within the range [-limit, limit]
            weightsHiddenOutput_[i][j] = (static_cast<float>(rand()) / RAND_MAX) * 2 * limit - limit;
        }
    }

    for (int i = 0; i < OUTPUT_SIZE; i++) 
    {// initialize the bias for output node i to a small random value within the range [-limit, limit]
        biasesOutput_[i] = (static_cast<float>(rand()) / RAND_MAX) * 2 * limit - limit; 
    }
}

// Prediction implementation
inline void NeuralNetwork::predict(
    const float input[INPUT_SIZE],
    float output[OUTPUT_SIZE]
) const
{
    float hidden[HIDDEN_SIZE];
    forward(input, hidden, output);
}

// Training implementation
inline float NeuralNetwork::trainSample(
    const float input[INPUT_SIZE],
    const float target[OUTPUT_SIZE]
)
{
    float hidden[HIDDEN_SIZE];
    float output[OUTPUT_SIZE];
    forward(input, hidden, output);

    float loss = categoricalCrossEntropyLoss(output, target);

    // Here you would typically perform backpropagation and update the weights
    // For now, we just return the loss
    return loss;
}
#endif
