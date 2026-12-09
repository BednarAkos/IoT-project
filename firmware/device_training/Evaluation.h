
#ifndef EVALUATION_H
#define EVALUATION_H

#include "Config.h"
#include "NeuralNetwork.h"

// Stores the results of evaluating a dataset
struct EvaluationMetrics
{
    float loss;      // Average loss over the evaluated dataset
    float accuracy;  // Accuracy over the evaluated dataset
};


// Evaluate a dataset without modifying the neural network
inline EvaluationMetrics evaluateDataset(
    const NeuralNetwork &network,
    const float inputs[][INPUT_SIZE],
    const uint8_t targets[][OUTPUT_SIZE],
    int sampleCount)
{
    EvaluationMetrics metrics = {0.0f, 0.0f};

    // Avoid division by zero.
    if (sampleCount <= 0)
    {
        return metrics;
    }

    int correctPredictions = 0;
    float totalLoss = 0.0f;

    // Evaluate every sample
    for (int i = 0; i < sampleCount; i++)
    {
        // 1. Get predicted probabilities
        float probabilities[OUTPUT_SIZE];
        network.predict(inputs[i], probabilities);

        // 2. Find the predicted class (highest probability)
        int predictedClass = 0;

        for (int j = 1; j < OUTPUT_SIZE; j++)
        {
            if (probabilities[j] > probabilities[predictedClass])
            {
                predictedClass = j;
            }
        }

        // 3. Find the actual class from the one-hot target
        int actualClass = 0;

        for (int j = 1; j < OUTPUT_SIZE; j++)
        {
            if (targets[i][j] > targets[i][actualClass])
            {
                actualClass = j;
            }
        }

        // 4. Check whether the prediction is correct
        if (predictedClass == actualClass)
        {
            correctPredictions++;
        }

        // 5. Convert target to float for the loss function
        float target[OUTPUT_SIZE];

        for (int j = 0; j < OUTPUT_SIZE; j++)
        {
            target[j] = static_cast<float>(targets[i][j]);
        }

        totalLoss += categoricalCrossEntropyLoss(probabilities, target);
    }

    // Calculate average loss and accuracy.
    metrics.loss = totalLoss / sampleCount;
    metrics.accuracy = static_cast<float>(correctPredictions) / sampleCount;

    return metrics;
}

#endif // EVALUATION_H
