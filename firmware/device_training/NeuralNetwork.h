#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "Config.h"
#include "Forprop.h"
#include "Loss.h"
#include "Backprop.h"
#include "Optimizer.h"
#include <cstdlib> // for rand() and RAND_MAX
#include <ctime>   // for seeding the random number generator
#include <cmath>   // for mathematical functions like exp() used in softmax
#include "batch.h" // for handling batches of training samples
#include <cstring> // for memcpy

class NeuralNetwork
{

public:
    // Constructor: prepares the network object
    NeuralNetwork();

    void initialize(); // Initializes the network parameters with small random values

    // Calculate the output probabilities for a given input, does not modify the network parameters
    void predict(
        const float input[INPUT_SIZE],
        float output[OUTPUT_SIZE]) const;

    // Train the network using a batch of samples, returns the average loss over the batch
    float trainBatch(
        const Batch &batch);

    // Copy all 291 weights out/in as one flat array, order: W1, b1, W2, b2
    void getWeights(float *flat) const;
    void setWeights(const float *flat);

private: // they cannot be accessed from outside the class directly
         // they can be only updated through the class's own methods (public or private)
    // Parameters connecting the input layer to the hidden layer
    float weightsInputHidden_[INPUT_SIZE][HIDDEN_SIZE];
    float biasesHidden_[HIDDEN_SIZE];

    // Parameters connecting the hidden layer to the output layer
    float weightsHiddenOutput_[HIDDEN_SIZE][OUTPUT_SIZE];
    float biasesOutput_[OUTPUT_SIZE];

    // Performs the complete forward propagation, returns hidden activations and output probabilities
    void forward(
        const float input[INPUT_SIZE],
        float hidden[HIDDEN_SIZE],       // stores the activations of the hidden layer nodes
        float probabilities[OUTPUT_SIZE] // stores the output probabilities after the softmax
    ) const;
};

//----------------------
// Implementing the functions declared in the NeuralNetwork class
inline void NeuralNetwork::forward(
    const float input[INPUT_SIZE],
    float hidden[HIDDEN_SIZE],
    float probabilities[OUTPUT_SIZE]) const
{
    // Calculate hidden layer activations using Dense + ReLU
    forwardHiddenLayer(
        input,
        weightsInputHidden_,
        biasesHidden_,
        hidden);

    // Calculate output logits using the hidden activations
    float logits[OUTPUT_SIZE];

    forwardOutputLayer(
        hidden,
        weightsHiddenOutput_,
        biasesOutput_,
        logits);

    // Convert output logits into probabilities
    softmax(logits, probabilities);
}

// Constructor implementation
inline NeuralNetwork::NeuralNetwork()
{ // initialize the network parameters
    initialize();
}

// Initialization implementation
inline void NeuralNetwork::initialize()
{
    float limit = 0.1f; // small random initialization limit

    for (int i = 0; i < INPUT_SIZE; i++) // iterate over each input node
    {
        for (int j = 0; j < HIDDEN_SIZE; j++) // for the input node i to each hidden node j
        {                                     // initialize the weight_ij with a small random value in the range [-limit, limit]
            weightsInputHidden_[i][j] = (static_cast<float>(rand()) / RAND_MAX) * 2 * limit - limit;
        }
    }

    for (int i = 0; i < HIDDEN_SIZE; i++) // iterate over each hidden node
    {                                     // initialize the bias for hidden node i to a small random value
        biasesHidden_[i] = (static_cast<float>(rand()) / RAND_MAX) * 2 * limit - limit;
    }

    for (int i = 0; i < HIDDEN_SIZE; i++) // iterate over each hidden node
    {
        for (int j = 0; j < OUTPUT_SIZE; j++) // for the hidden node i to each output node j
        {                                     // initialize the weight from hidden node i to output node j with a small random value in the range [-limit, limit]
            weightsHiddenOutput_[i][j] = (static_cast<float>(rand()) / RAND_MAX) * 2 * limit - limit;
        }
    }

    for (int i = 0; i < OUTPUT_SIZE; i++)
    { // initialize the bias for output node i to a small random value in the range [-limit, limit]
        biasesOutput_[i] = (static_cast<float>(rand()) / RAND_MAX) * 2 * limit - limit;
    }
}

// Prediction implementation
inline void NeuralNetwork::predict(
    const float input[INPUT_SIZE],
    float output[OUTPUT_SIZE]) const
{
    float hidden[HIDDEN_SIZE];
    forward(input, hidden, output);
}

// ---------------------------
// Training implementation
inline float NeuralNetwork::trainBatch(const Batch &batch)
{
    // Do nothing if the batch contains no samples
    if (batch.isEmpty())
    {
        return 0.0f;
    }

    // Initialize the accumulated gradients to zero
    Gradients accumulatedGradients = {};

    // Temporary storage for the gradients of one sample
    Gradients sampleGradients;

    float totalLoss = 0.0f;

    // Process every sample in the batch
    for (int sampleIndex = 0; sampleIndex < batch.size(); sampleIndex++)
    {
        // Get the input features and target of this sample
        const float *input = batch.getInput(sampleIndex);
        const float *target = batch.getTarget(sampleIndex);

        // Temporary storage for forward propagation
        float hidden[HIDDEN_SIZE];
        float probabilities[OUTPUT_SIZE];

        // Forward propagation
        forward(input, hidden, probabilities);

        // Calculate the loss for this sample
        totalLoss += categoricalCrossEntropyLoss(probabilities, target);

        // Calculate the gradients for this sample
        backpropagate(
            input,
            hidden,
            probabilities,
            target,
            weightsHiddenOutput_,
            sampleGradients);

        // Accumulate the gradients
        for (int i = 0; i < INPUT_SIZE; i++) // go through each input node
        {
            for (int j = 0; j < HIDDEN_SIZE; j++) // go through each hidden node connected to the input node
            {                                     // sum in the gradient for the weight connecting input node i to hidden node j
                accumulatedGradients.weightsInputHidden[i][j] += sampleGradients.weightsInputHidden[i][j];
            }
        }

        for (int j = 0; j < HIDDEN_SIZE; j++) // go through each hidden node to accumulate its bias gradient
        {                                     // sum in the gradient for the bias of hidden node j
            accumulatedGradients.biasesHidden[j] += sampleGradients.biasesHidden[j];
        }

        for (int i = 0; i < HIDDEN_SIZE; i++) // go through each hidden node
        {
            for (int j = 0; j < OUTPUT_SIZE; j++) // go through each output node connected to the hidden node
            {                                     // sum in the gradient for the weight connecting hidden node i to output node j
                accumulatedGradients.weightsHiddenOutput[i][j] += sampleGradients.weightsHiddenOutput[i][j];
            }
        }

        for (int j = 0; j < OUTPUT_SIZE; j++) // go through each output node to accumulate its bias gradient
        {                                     // sum in the gradient for the bias of output node j
            accumulatedGradients.biasesOutput[j] += sampleGradients.biasesOutput[j];
        }
    }

    // Calculate the average gradients
    const float inverseBatchSize = 1.0f / batch.size(); // 1/batch size

    for (int i = 0; i < INPUT_SIZE; i++) // go through each input node
    {
        for (int j = 0; j < HIDDEN_SIZE; j++) // go through each hidden node connected to the input node
        {                                     // average the gradients
            accumulatedGradients.weightsInputHidden[i][j] *= inverseBatchSize;
        }
    }

    for (int j = 0; j < HIDDEN_SIZE; j++) // go through each hidden node to average its bias gradient
    {                                     // average the bias gradients for the hidden nodes
        accumulatedGradients.biasesHidden[j] *= inverseBatchSize;
    }

    for (int i = 0; i < HIDDEN_SIZE; i++) // go through each hidden node to average its outgoing weight gradients
    {
        for (int j = 0; j < OUTPUT_SIZE; j++) // go through each output node connected to the hidden node
        {                                     // average the gradients for the weight connecting hidden node i to output node j
            accumulatedGradients.weightsHiddenOutput[i][j] *= inverseBatchSize;
        }
    }

    for (int j = 0; j < OUTPUT_SIZE; j++) // go through each output node to average its bias gradient
    {                                     // average the bias gradients for the output nodes
        accumulatedGradients.biasesOutput[j] *= inverseBatchSize;
    }

    // Update the network parameters once using the average gradients
    SGD(
        weightsInputHidden_,
        biasesHidden_,
        weightsHiddenOutput_,
        biasesOutput_,
        accumulatedGradients);

    // Return the average loss calculated before the update
    return totalLoss * inverseBatchSize;
}

// Copy all weights out as one flat array (used to send them over BLE)
inline void NeuralNetwork::getWeights(float *flat) const
{
    memcpy(flat, weightsInputHidden_, sizeof(weightsInputHidden_)); // W1: 32 x 8
    flat += INPUT_SIZE * HIDDEN_SIZE;
    memcpy(flat, biasesHidden_, sizeof(biasesHidden_)); // b1: 8
    flat += HIDDEN_SIZE;
    memcpy(flat, weightsHiddenOutput_, sizeof(weightsHiddenOutput_)); // W2: 8 x 3
    flat += HIDDEN_SIZE * OUTPUT_SIZE;
    memcpy(flat, biasesOutput_, sizeof(biasesOutput_)); // b2: 3
}

// Load all weights from one flat array (start weights, or the average from board A)
inline void NeuralNetwork::setWeights(const float *flat)
{
    memcpy(weightsInputHidden_, flat, sizeof(weightsInputHidden_));
    flat += INPUT_SIZE * HIDDEN_SIZE;
    memcpy(biasesHidden_, flat, sizeof(biasesHidden_));
    flat += HIDDEN_SIZE;
    memcpy(weightsHiddenOutput_, flat, sizeof(weightsHiddenOutput_));
    flat += HIDDEN_SIZE * OUTPUT_SIZE;
    memcpy(biasesOutput_, flat, sizeof(biasesOutput_));
}

#endif
