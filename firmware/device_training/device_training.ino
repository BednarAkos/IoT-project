#include "NeuralNetwork.h"
#include "training_data.h"
#include "Config.h"

// Create the neural network and batch objects
NeuralNetwork network;
Batch batch;

// Train the network using the training dataset
void trainModel()
{
    Serial.println("Entered trainModel!");

    Serial.println("Starting training...");

    // Repeat the training process for the configured number of epochs
    for (int epoch = 0; epoch < EPOCHS; epoch++)
    {
        float totalLoss = 0.0f;
        int samplesProcessed = 0;

        // Go through every sample in the training dataset
        for (int i = 0; i < N_TRAIN; i++)
        {
            // Add the current sample to the batch
            batch.addSample(TRAIN_X[i], TRAIN_Y[i]);

            // Train once the batch is full
            if (batch.isFull())
            {
                // Determine the number of samples in the current batch
                int currentBatchSize = batch.size();
                // Train the network using the current batch and obtain the loss
                float batchLoss = network.trainBatch(batch);

                // Accumulate the total loss for this epoch
                totalLoss += batchLoss * currentBatchSize;
                samplesProcessed += currentBatchSize;

                // Empty the batch for the next samples
                batch.reset();
            }
        }

        // Process any remaining samples in a partially filled batch
        if (!batch.isEmpty())
        {
            int currentBatchSize = batch.size();

            float batchLoss = network.trainBatch(batch);

            totalLoss += batchLoss * currentBatchSize;
            samplesProcessed += currentBatchSize;

            batch.reset();
        }

        // Calculate the average loss across all training samples
        float averageLoss = totalLoss / samplesProcessed;

        Serial.print("Epoch ");
        Serial.print(epoch + 1);
        Serial.print("/");
        Serial.print(EPOCHS);
        Serial.print(" - Loss: ");
        Serial.println(averageLoss, 6);
        Serial.print("Samples processed: ");
        Serial.println(samplesProcessed);
    }

    Serial.println("Training completed.");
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
            Serial.println("About to call trainModel...");

            trainModel();

            Serial.println("trainModel finished!");
        }
    }
}