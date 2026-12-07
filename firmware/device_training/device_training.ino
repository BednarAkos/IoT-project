#include "NeuralNetwork.h"
#include "Loss.h"
#include "Forprop.h"
#include "Optimizer.h"
#include "Batch.h"
#include "Config.h"
#include "Comms.h"
#include <math.h>

enum Mode {
    BATCHING,
    TRAINING,
    INFERENCE,
    FEDERATED_LEARNING
};

Mode currentMode = TRAINING;

void loop() {
    switch (currentMode) {
        case BATCHING:
            //batch();
            break;
        case TRAINING:
            //train();
            break;

        case INFERENCE:
            //predict();
            break;

        case FEDERATED_LEARNING:
            //federatedLearning();
            break;
    }
}

void setup() {
    Serial.begin(SERIAL_BAUD_RATE);
}