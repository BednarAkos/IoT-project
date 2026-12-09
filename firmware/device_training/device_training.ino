
#include "Config.h"
#include "NeuralNetwork.h"
#include "Evaluation.h"

// Include only the dataset corresponding to the selected mode.
#if OPERATING_MODE == MODE_EMBEDDED_DATASET

#include "training_data_mode_1.h"

#elif OPERATING_MODE == MODE_RAW_AUDIO

#include "training_data_mode_2.h" 

#endif

// Create the neural network and batch objects.
NeuralNetwork network;
Batch batch;






// -----------------------------------------------------------------------------
// Mode 1: Training using the embedded dataset
// -----------------------------------------------------------------------------

#if OPERATING_MODE == MODE_EMBEDDED_DATASET

void trainModel()
 {

  Serial.println("Entered trainModel!");
  Serial.println("Starting training...");

  // Repeat the training process for the configured number of epochs.
  for (int epoch = 0; epoch < EPOCHS; epoch++) 
  {
    float totalLoss = 0.0f;
    int samplesProcessed = 0;

    // Go through every sample in the training dataset.
    for (int i = 0; i < N_TRAIN; i++) {
      // Add the current sample to the batch.
      batch.addSample(TRAIN_X[i], TRAIN_Y[i]);

      // Train once the batch is full.
      if (batch.isFull()) {
        // Determine the number of samples in the current batch.
        int currentBatchSize = batch.size();

        // Train the network using the current batch and obtain the loss.
        float batchLoss = network.trainBatch(batch);

        // Accumulate the total loss for this epoch.
        totalLoss += batchLoss * currentBatchSize;
        samplesProcessed += currentBatchSize;

        // Empty the batch for the next samples.
        batch.reset();
      }
    }

    // Process any remaining samples in a partially filled batch.
    if (!batch.isEmpty()) {
      int currentBatchSize = batch.size();

      float batchLoss = network.trainBatch(batch);

      totalLoss += batchLoss * currentBatchSize;
      samplesProcessed += currentBatchSize;

      batch.reset();
    

    }


    // Calculate the average training loss.
float averageLoss = totalLoss / samplesProcessed;

Serial.print("Epoch ");
Serial.print(epoch + 1);
Serial.print("/");
Serial.println(EPOCHS);

Serial.print("Training Loss: ");
Serial.println(averageLoss, 6);

Serial.print("Samples processed: ");
Serial.println(samplesProcessed);

// Optional validation after the epoch
// -------------------------------------------------------------------------

if (ENABLE_VALIDATION) {

  EvaluationMetrics validationMetrics = evaluateDataset(network, TEST_X, TEST_Y, N_TEST);

  Serial.print("Validation Loss: ");
  Serial.println(validationMetrics.loss, 6);

  Serial.print("Validation Accuracy: ");
  Serial.print(validationMetrics.accuracy * 100.0f, 2);
  Serial.println("%");
  }

 
}
 Serial.println("Training completed.");
 }

#endif


// -----------------------------------------------------------------------------
// Mode 2: Training using raw audio received from the laptop
// -----------------------------------------------------------------------------

#if OPERATING_MODE == MODE_RAW_AUDIO

void trainModel() {
  Serial.println("Mode 2: Raw audio training.");
  Serial.println("Not implemented yet.");

  // Future implementation:
  // 1. Receive raw audio samples from the laptop.
  // 2. Extract features using FeatureExtraction.h.
  // 3. Normalize the extracted features.
  // 4. Store the prepared samples in TRAIN_X and TRAIN_Y.
  // 5. Train the network using the same training procedure as Mode 1.
  // 6. Evaluate the network using TEST_X and TEST_Y.
}

#endif


// -----------------------------------------------------------------------------
// Mode 3: Federated learning
// -----------------------------------------------------------------------------

#if OPERATING_MODE == MODE_FEDERATED

void trainModel() {
  Serial.println("Mode 3: Federated learning.");
  Serial.println("Not implemented yet.");

  // Future implementation:
  // 1. Perform local training.
  // 2. Exchange model parameters with the other Arduino.
  // 3. Aggregate the parameters using federated averaging.
  // 4. Update the network with the aggregated parameters.
}

#endif


// -----------------------------------------------------------------------------
// Arduino setup and main loop
// -----------------------------------------------------------------------------

void setup() {
  Serial.begin(SERIAL_BAUD_RATE);

  Serial.println("Neural network ready.");
  Serial.println("Send START to begin training.");
}

void loop() {
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();

    Serial.print("Received: ");
    Serial.println(command);

    if (command == "START") {
      Serial.println("Command recognized!");
      Serial.println("About to call trainModel...");

      trainModel();

      Serial.println("trainModel finished!");
    }
  }
}
