#ifndef LOSS_H
#define LOSS_H

#include "Config.h"
#include <math.h>
// Categorical cross-entropy loss function for multi-class classification
inline float categoricalCrossEntropyLoss(
    const float predicted[OUTPUT_SIZE],
    const float target[OUTPUT_SIZE]) 
{
    float loss = 0.0f;
    for (int i = 0; i < OUTPUT_SIZE; i++) 
    {
        // Avoid log(0) by adding a small epsilon
        float p = predicted[i] > 1e-7f ? predicted[i] : 1e-7f;
        loss -= target[i] * logf(p);
    }
    return loss;
}



#endif // LOSS_H