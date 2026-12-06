#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "Config.h"


//--------------------------
class NeuralNetwork {
public:
    NeuralNetwork();

    void initialize();
    void predict(const float input[INPUT_SIZE], float output[OUTPUT_SIZE]) const;

    // Returns the loss for this sample, then updates the weights.
    float trainSample(const float input[INPUT_SIZE],const float target[OUTPUT_SIZE]);

private:
    float weightsInputHidden_[INPUT_SIZE][HIDDEN1_SIZE];
    float biasesHidden_[HIDDEN1_SIZE];

    float weightsHiddenOutput_[HIDDEN1_SIZE][OUTPUT_SIZE];
    float biasesOutput_[OUTPUT_SIZE];

    void forward(const float input[INPUT_SIZE],
                 float hidden[HIDDEN1_SIZE],
                 float output[OUTPUT_SIZE]) const;
};
//--------------------------

// Implementation
inline void NeuralNetwork::predict(
 const float input[INPUT_SIZE],
    float output[OUTPUT_SIZE]
) const
{
    float hidden[HIDDEN1_SIZE];
    forward(input, hidden, output);
}

inline float NeuralNetwork::trainSample(
    const float input[INPUT_SIZE],
    const float target[OUTPUT_SIZE]
) {
    float hidden[HIDDEN1_SIZE];
    float output[OUTPUT_SIZE];
    forward(input, hidden, output);

    float loss = 0.0f;
    for (int i = 0; i < OUTPUT_SIZE; ++i) {
        float diff = output[i] - target[i];
        loss += diff * diff;
    }
    // Here you would normally update the weights using backpropagation.
    return loss;
}
//--------------------------



#endif // NEURAL_NETWORK_H