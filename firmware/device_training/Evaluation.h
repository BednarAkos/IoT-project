#ifndef EVALUATION_H
#define EVALUATION_H

#include "Config.h"
#include "NeuralNetwork.h"

// Stores the results of evaluating a dataset
struct EvaluationMetrics
{
    float loss;     // average loss over the evaluated dataset
    float accuracy; // accuracy over the evaluated dataset
};

// Evaluate a dataset without modifying the neural network
inline EvaluationMetrics evaluateDataset(
    const NeuralNetwork &network,
    const float inputs[][INPUT_SIZE],
    const uint8_t targets[][OUTPUT_SIZE],
    int sampleCount)
{
    EvaluationMetrics metrics = {0.0f, 0.0f};

    if (sampleCount <= 0) // avoid division by zero
    {
        return metrics;
    }

    int correctPredictions = 0;
    float totalLoss = 0.0f;

    // Evaluate every sample
    for (int i = 0; i < sampleCount; i++)
    {
        // Get predicted probabilities
        float probabilities[OUTPUT_SIZE];
        network.predict(inputs[i], probabilities);

        // Find the predicted class (highest probability)
        int predictedClass = 0;

        for (int j = 1; j < OUTPUT_SIZE; j++)
        {
            if (probabilities[j] > probabilities[predictedClass])
            {
                predictedClass = j;
            }
        }

        // Find the actual class from the one-hot target
        int actualClass = 0;

        for (int j = 1; j < OUTPUT_SIZE; j++)
        {
            if (targets[i][j] > targets[i][actualClass])
            {
                actualClass = j;
            }
        }

        // Check whether the prediction is correct
        if (predictedClass == actualClass)
        {
            correctPredictions++;
        }

        // Convert target to float for the loss function
        float target[OUTPUT_SIZE];

        for (int j = 0; j < OUTPUT_SIZE; j++)
        {
            target[j] = static_cast<float>(targets[i][j]);
        }

        totalLoss += categoricalCrossEntropyLoss(probabilities, target);
    }

    // Calculate average loss and accuracy
    metrics.loss = totalLoss / sampleCount;
    metrics.accuracy = static_cast<float>(correctPredictions) / sampleCount;

    return metrics;
}

#endif // EVALUATION_H
