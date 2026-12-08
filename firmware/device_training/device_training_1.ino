#include "Config.h"
#include "NeuralNetwork.h"

// Include the embedded dataset only when Mode 1 is selected.
// This avoids compiling the large dataset into Modes 2 and 3.
#if OPERATING_MODE == MODE_EMBEDDED_DATASET
#include "training_data.h"
#endif

// Create the neural network and batch objects.
NeuralNetwork network;
Batch batch;

// Statistics collected during one training epoch.
struct EpochStats
{
    float totalLoss;
    int samplesProcessed;
};


// Shared training pipeline
// -----------------------------------------------------------------------------

// Add one prepared sample to the batch.
// When the batch becomes full, train the network and update the epoch statistics.
bool processSample(
    const float input[INPUT_SIZE],
    const uint8_t target[OUTPUT_SIZE],
    EpochStats &stats)
{
    // Add the sample to the shared batch.
    if (!batch.addSample(input, target))
    {
        Serial.println("Error: could not add sample to batch.");
        batch.reset();
        return false;
    }

    // Train once the batch is full.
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

// Process any remaining samples in a partially filled batch and report the epoch.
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
        Serial.println("Error: no training samples were processed in this epoch.");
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

        // Mode 1 is responsible for acquiring samples from the embedded dataset.
        for (int i = 0; i < N_TRAIN; i++)
        {
            if (!processSample(TRAIN_X[i], TRAIN_Y[i], stats))
            {
                return;
            }
        }

        // Shared handling of a partial batch and epoch reporting.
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
    Serial.println("Placeholder: audio acquisition and feature extraction are not implemented yet.");

    // Future mode-specific workflow:
    // 1. Request an audio sample and its label from the laptop.
    // 2. Receive the PCM audio data.
    // 3. Extract the features and normalize them.
    // 4. Pass the prepared input and target to processSample().
    // 5. Use finishEpoch() to process the final partial batch and report the epoch.
}

#endif

// -----------------------------------------------------------------------------
// Mode 3: federated learning
// -----------------------------------------------------------------------------

#if OPERATING_MODE == MODE_FEDERATED

void runMode3()
{
    Serial.println("Mode 3: federated learning");
    Serial.println("Placeholder: federated communication and aggregation are not implemented yet.");

    // Future mode-specific workflow:
    // 1. Acquire this device's local training samples.
    // 2. Pass prepared samples to processSample().
    // 3. Use finishEpoch() to complete local training epochs.
    // 4. Exchange model parameters and perform federated aggregation.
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

void setup()
{
    Serial.begin(SERIAL_BAUD_RATE);

    Serial.println("Neural network ready.");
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
            Serial.println("Command recognized!");
            Serial.println("Starting selected mode...");

            startSelectedMode();

            Serial.println("Selected mode finished!");
        }
    }
}
