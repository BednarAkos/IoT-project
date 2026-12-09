
#include "Config.h"
#include "NeuralNetwork.h"

// Include only the dataset corresponding to the selected mode.
#if OPERATING_MODE == MODE_EMBEDDED_DATASET
#include "training_data_mode_1.h"
#elif OPERATING_MODE == MODE_RAW_AUDIO
#include "training_data_mode_2.h"
#endif

// Shared neural network and batch objects.
NeuralNetwork network;
Batch batch;

// Statistics collected during one training epoch.
struct EpochStats
{
    float totalLoss;
    int samplesProcessed;
};

// -----------------------------------------------------------------------------
// Shared training pipeline
// -----------------------------------------------------------------------------

// Add one prepared sample to the batch.
// Train the network whenever the batch becomes full.
bool processSample(
    const float input[INPUT_SIZE],
    const uint8_t target[OUTPUT_SIZE],
    EpochStats &stats)
{
    if (!batch.addSample(input, target))
    {
        Serial.println("Error: could not add sample to batch.");
        batch.reset();
        return false;
    }

    if (batch.isFull())
    {
        int currentBatchSize = batch.size();
        float batchLoss = network.trainBatch(batch);

        stats.totalLoss += batchLoss * currentBatchSize;
        stats.samplesProcessed += currentBatchSize;

        batch.reset();
    }

    return true;
}

// Process any remaining samples and report the epoch loss.
void finishEpoch(int epoch, EpochStats &stats)
{
    if (!batch.isEmpty())
    {
        int currentBatchSize = batch.size();
        float batchLoss = network.trainBatch(batch);

        stats.totalLoss += batchLoss * currentBatchSize;
        stats.samplesProcessed += currentBatchSize;

        batch.reset();
    }

    if (stats.samplesProcessed == 0)
    {
        Serial.println("Error: no training samples were processed.");
        return;
    }

    float averageLoss = stats.totalLoss / stats.samplesProcessed;

    Serial.print("Epoch ");
    Serial.print(epoch + 1);
    Serial.print("/");
    Serial.print(EPOCHS);
    Serial.print(" - Loss: ");
    Serial.println(averageLoss, 6);

    Serial.print("Samples processed: ");
    Serial.println(stats.samplesProcessed);
}

// -----------------------------------------------------------------------------
// Mode 1: training from the embedded, preprocessed dataset
// -----------------------------------------------------------------------------

#if OPERATING_MODE == MODE_EMBEDDED_DATASET

void runMode1()
{
    Serial.println("Mode 1: embedded dataset training");
    Serial.println("Starting training...");

    for (int epoch = 0; epoch < EPOCHS; epoch++)
    {
        EpochStats stats = {0.0f, 0};

        // Use the preprocessed and normalized training dataset.
        for (int i = 0; i < N_TRAIN; i++)
        {
            if (!processSample(TRAIN_X[i], TRAIN_Y[i], stats))
            {
                return;
            }
        }

        finishEpoch(epoch, stats);
    }

    Serial.println("Training completed.");
}

#endif

// -----------------------------------------------------------------------------
// Mode 2: training from raw audio samples received from the laptop
// -----------------------------------------------------------------------------

#if OPERATING_MODE == MODE_RAW_AUDIO

void runMode2()
{
    Serial.println("Mode 2: raw audio training");
    Serial.println("Not implemented yet.");

    // Future implementation:
    // 1. Receive the training and test datasets from the laptop.
    // 2. Receive raw audio samples and their labels.
    // 3. Extract features using FeatureExtraction.h.
    // 4. Normalize the extracted features.
    // 5. Store the prepared samples in TRAIN_X and TRAIN_Y.
    // 6. Train using the shared training pipeline.
    // 7. Evaluate using TEST_X and TEST_Y.
}

#endif

// -----------------------------------------------------------------------------
// Mode 3: federated learning
// -----------------------------------------------------------------------------

#if OPERATING_MODE == MODE_FEDERATED

void runMode3()
{
    Serial.println("Mode 3: federated learning");
    Serial.println("Not implemented yet.");

    // Future implementation:
    // 1. Perform local training using the shared training pipeline.
    // 2. Exchange model parameters with the other Arduino.
    // 3. Aggregate the parameters using federated averaging.
    // 4. Update the neural network with the aggregated parameters.
}

#endif

// -----------------------------------------------------------------------------
// Select the mode at compile time using OPERATING_MODE in Config.h
// -----------------------------------------------------------------------------

void startSelectedMode()
{
#if OPERATING_MODE == MODE_EMBEDDED_DATASET
    runMode1();
#elif OPERATING_MODE == MODE_RAW_AUDIO
    runMode2();
#elif OPERATING_MODE == MODE_FEDERATED
    runMode3();
#else
#error "Invalid OPERATING_MODE in Config.h"
#endif
}

// -----------------------------------------------------------------------------
// Arduino setup and main loop
// -----------------------------------------------------------------------------

void setup()
{
    Serial.begin(SERIAL_BAUD_RATE);

    Serial.println("Neural network ready.");
    Serial.print("Selected operating mode: ");
    Serial.println(OPERATING_MODE);
    Serial.println("Send START to begin training.");
}

void loop()
{
    if (Serial.available() > 0)
    {
        String command = Serial.readStringUntil('\n');
        command.trim();

        Serial.print("Received: ");
        Serial.println(command);

        if (command == "START")
        {
            Serial.println("Starting selected mode...");

            startSelectedMode();

            Serial.println("Selected mode finished.");
        }
    }
}
