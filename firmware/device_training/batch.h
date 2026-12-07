
#ifndef BATCH_H
#define BATCH_H

#include "Config.h"
#include <stdint.h>

class Batch
{
public:

    // Constructor: starts with an empty batch.
    Batch() : currentSize_(0) {}

    // Add one sample to the batch.
    // Returns false if the batch is already full.
    bool addSample(
        const float input[INPUT_SIZE],
        const uint8_t target[OUTPUT_SIZE]
    )
    {
        if (isFull())
        {
            return false;
        }

        // Copy input features into the next available position.
        for (int i = 0; i < INPUT_SIZE; i++)
        {
            inputs_[currentSize_][i] = input[i];
        }

        // Convert the integer target into floating-point values.
        for (int j = 0; j < OUTPUT_SIZE; j++)
        {
            targets_[currentSize_][j] =static_cast<float>(target[j]);
        }

        currentSize_++;

        return true;
    }

    // Check whether the batch has reached its maximum capacity.
    bool isFull() const
    {
        return currentSize_ >= BATCH_SIZE;
    }

    // Check whether the batch contains no samples.
    bool isEmpty() const
    {
        return currentSize_ == 0;
    }

    // Return the number of samples currently stored.
    int size() const
    {
        return currentSize_;
    }

    // Access the input features of a stored sample.
    const float* getInput(int sampleIndex) const
    {
        if (sampleIndex < 0 || sampleIndex >= currentSize_)
        {
            return nullptr;
        }

        return inputs_[sampleIndex];
    }

    // Access the target of a stored sample.
    const float* getTarget(int sampleIndex) const
    {
        if (sampleIndex < 0 || sampleIndex >= currentSize_)
        {
            return nullptr;
        }

        return targets_[sampleIndex];
    }

    // Empty the batch so it can be reused.
    void reset()
    {
        currentSize_ = 0;
    }

private:

    // Storage for input features and corresponding targets.
    float inputs_[BATCH_SIZE][INPUT_SIZE];
    float targets_[BATCH_SIZE][OUTPUT_SIZE];

    // Number of samples currently stored.
    int currentSize_;
};

#endif // BATCH_H
