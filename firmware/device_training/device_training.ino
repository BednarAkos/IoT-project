#include "Config.h"
#include "NeuralNetwork.h"
#include "Evaluation.h"

// Include only the dataset corresponding to the selected mode
#if OPERATING_MODE == MODE_EMBEDDED_DATASET

#include "training_data_mode_1.h"

#elif OPERATING_MODE == MODE_RAW_AUDIO

#include "training_data_mode_2.h"
#include "FeatureExtraction.h"

#elif OPERATING_MODE == MODE_FEDERATED

#include "initial_weights.h" // the same start weights for both boards
#if FEDERATED_ROLE == BOARD_A
#include "training_data_board_A.h" // piano + other clips
#else
#include "training_data_board_B.h" // guitar + other clips
#endif

#include "Comms.h"

#endif

// Create the neural network and batch objects
NeuralNetwork network;
Batch batch;

// Shared by mode 1 and mode 3: train and test with the data stored in flash
#if OPERATING_MODE == MODE_EMBEDDED_DATASET || OPERATING_MODE == MODE_FEDERATED

int epochsDone = 0; // epochs trained so far, the network keeps its weights between calls

// Train for "epochs" epochs on TRAIN_X / TRAIN_Y and print the loss and validation result of each
void trainEpochs(int epochs, int totalEpochs)
{
    for (int e = 0; e < epochs; e++)
    {
        float totalLoss = 0.0f;
        int samplesProcessed = 0;

        // Go through every sample in the training dataset
        for (int i = 0; i < N_TRAIN; i++)
        {
            batch.addSample(TRAIN_X[i], TRAIN_Y[i]);

            // Train once the batch is full
            if (batch.isFull())
            {
                int currentBatchSize = batch.size();         // determine the number of samples in the current batch
                float batchLoss = network.trainBatch(batch); // train the NN using the current batch and get the loss
                totalLoss += batchLoss * currentBatchSize;   // accumulate the total loss for this epoch
                samplesProcessed += currentBatchSize;        // empty the batch for the next samples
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

        epochsDone++;
        Serial.print("Epoch ");
        Serial.print(epochsDone);
        Serial.print("/");
        Serial.println(totalEpochs);
        Serial.print("Training Loss: ");
        Serial.println(totalLoss / samplesProcessed, 6);
        Serial.print("Samples processed: ");
        Serial.println(samplesProcessed);

        // Validation set after each epoch
        if (ENABLE_VALIDATION)
        {
            EvaluationMetrics validationMetrics = evaluateDataset(network, VAL_X, VAL_Y, N_VAL);
            Serial.print("Validation Loss: ");
            Serial.println(validationMetrics.loss, 6);
            Serial.print("Validation Accuracy: ");
            Serial.print(validationMetrics.accuracy * 100.0f, 2);
            Serial.println("%");
        }
    }
}

// Test the network on the test set and print the result
void printTestResult()
{
    EvaluationMetrics testMetrics = evaluateDataset(network, TEST_X, TEST_Y, N_TEST);
    Serial.print("Test Loss: ");
    Serial.println(testMetrics.loss, 6);
    Serial.print("Test Accuracy: ");
    Serial.print(testMetrics.accuracy * 100.0f, 2);
    Serial.println("%");
}

#endif

// Mode 1: Training using the embedded dataset
#if OPERATING_MODE == MODE_EMBEDDED_DATASET

void trainModel()
{
    Serial.println("Entered trainModel!");
    Serial.println("Starting training...");
    trainEpochs(EPOCHS, EPOCHS);
    Serial.println("Training completed.");
    printTestResult();
    Serial.println("TRAINING_DONE");
}

#endif

// Mode 2: Training using raw audio received from the laptop
#if OPERATING_MODE == MODE_RAW_AUDIO

constexpr int AUDIO_SAMPLES = 16000;
constexpr int AUDIO_CHUNK_SIZE = 128;
constexpr int AUDIO_CHUNK_BYTES = AUDIO_CHUNK_SIZE * sizeof(int16_t);
constexpr size_t CHUNK_BYTES = AUDIO_CHUNK_BYTES;

bool receiveBytes(uint8_t *buffer, size_t length)
{
    size_t received = 0;

    while (received < length) // read bytes until the requested length is fully received
    {
        // Reading bytes from the serial port into the buffer
        // This will block until at least one byte is available (or a timeout occurs)
        // Serial can only read char data
        // First arg is the position in the buffer where the new data should be written
        // Second arg is the maximum number of bytes to read
        // We can recieve 64 bytes at a time from the serial buffer

        size_t count = Serial.readBytes(reinterpret_cast<char *>(buffer + received), length - received);

        // if no bytes were read, it indicates a timeout or error
        if (count == 0)
        {
            return false;
        }

        received += count;
    }

    return true; // successfully received the requested number of bytes
}

bool receiveAudioAndExtractFeatures(float features[INPUT_SIZE])
{
    uint8_t byteBuffer[AUDIO_CHUNK_BYTES];
    int16_t sampleBuffer[AUDIO_CHUNK_SIZE];

    FeatureExtraction::begin();

    int samplesRemaining = AUDIO_SAMPLES;

    while (samplesRemaining > 0)
    {
        // Determine how many samples to read in this chunk
        // If the remaining samples are fewer than the chunk size, we only read the remaining samples
        // Otherwise we read a full chunk of AUDIO_CHUNK_SIZE samples

        int samplesThisChunk =
            (samplesRemaining < AUDIO_CHUNK_SIZE) ? samplesRemaining : AUDIO_CHUNK_SIZE;

        if (!receiveBytes(byteBuffer, CHUNK_BYTES))
        {
            return false;
        }

        // Iterate over each sample in the current chunk
        for (int i = 0; i < samplesThisChunk; i++) // we iterate over each sample in the current chunk
        {
            // Convert the byte pairs into signed 16-bit samples
            // It is converting two consecutive bytes from little-endian format into a signed 16-bit integer
            // It is needed as the python part use little-endian format for audio samples
            uint16_t value =
                static_cast<uint16_t>(byteBuffer[2 * i]) | (static_cast<uint16_t>(byteBuffer[2 * i + 1]) << 8);

            // Store the converted sample in the sample buffer
            sampleBuffer[i] = static_cast<int16_t>(value);
        }
        // Add the samples from this chunk to the feature extraction process
        FeatureExtraction::addSamples(sampleBuffer, samplesThisChunk);
        // Continue processing the remaining samples in the next chunks
        samplesRemaining -= samplesThisChunk;
    }
    // Retrieve the extracted features after processing all audio chunks
    FeatureExtraction::getFeatures(features);

    // Standardize using the training-set statistics
    for (int i = 0; i < INPUT_SIZE; i++)
    {
        features[i] = (features[i] - FEATURE_MEAN[i]) / FEATURE_STD[i];
    }

    return true;
}

bool storeRecording(
    const float features[INPUT_SIZE], int label)
{
    // Check if the label is in the valid range for the output classes
    // The label is coming in a form of 0, 1, or 2 corresponding to the output classes
    if (label < 0 || label >= OUTPUT_SIZE)
    {
        return false;
    }
    // Prepare the one-hot encoded target array based on the label
    uint8_t target[OUTPUT_SIZE] = {0, 0, 0};
    target[label] = 1;

    // First 600 recordings: training set
    if (N_TRAIN < MAX_TRAINING_SAMPLES)
    {
        for (int i = 0; i < INPUT_SIZE; i++)
        {
            TRAIN_X[N_TRAIN][i] = features[i];
        }

        for (int i = 0; i < OUTPUT_SIZE; i++)
        {
            TRAIN_Y[N_TRAIN][i] = target[i];
        }

        N_TRAIN++;   // update the count of training samples
        return true; // successfully stored in training set
    }

    // Next 150 recordings: validation set
    if (N_VAL < MAX_VALIDATION_SAMPLES)
    {
        for (int i = 0; i < INPUT_SIZE; i++)
        {
            VAL_X[N_VAL][i] = features[i];
        }

        for (int i = 0; i < OUTPUT_SIZE; i++)
        {
            VAL_Y[N_VAL][i] = target[i];
        }

        N_VAL++;     // update the count of validation samples
        return true; // successfully stored in validation set
    }

    // Final 300 recordings: test set
    if (N_TEST < MAX_TEST_SAMPLES)
    {
        for (int i = 0; i < INPUT_SIZE; i++)
        {
            TEST_X[N_TEST][i] = features[i];
        }

        for (int i = 0; i < OUTPUT_SIZE; i++)
        {
            TEST_Y[N_TEST][i] = target[i];
        }

        N_TEST++;    // update the count of test samples
        return true; // successfully stored in test set
    }

    return false; // failed to store the recording as all datasets are full
}

bool datasetsFull()
{
    return N_TRAIN == MAX_TRAINING_SAMPLES && // check if training set is full
           N_VAL == MAX_VALIDATION_SAMPLES && // check if validation set is full
           N_TEST == MAX_TEST_SAMPLES;        // check if test set is full
}

void handleRecording(const String &header)
{
    int label;
    int sampleCount;
    // Parsing a message header of the form "REC,<label>,<sampleCount>"
    if (sscanf(header.c_str(), "REC,%d,%d", &label, &sampleCount) != 2)
    { // if it fails to retrieve both label and sample count correctly
        Serial.println("ERROR");
        return;
    }

    if (label < 0 || label >= OUTPUT_SIZE || sampleCount != AUDIO_SAMPLES)
    { // if the label is out of range or the sample count is incorrect
        Serial.println("ERROR");
        return;
    }

    if (datasetsFull())
    {
        Serial.println("FULL");
        return;
    }

    // Tell the sender that binary audio can now be transmitted
    Serial.println("READY");

    float features[INPUT_SIZE];

    if (!receiveAudioAndExtractFeatures(features)) // if audio reception or feature extraction fails
    {
        Serial.println("ERROR");
        return;
    }

    if (!storeRecording(features, label)) // if storing the recording fails (all datasets might be full)
    {
        Serial.println("ERROR");
        return;
    }

    if (datasetsFull())
    {
        Serial.println("FULL");
    }
    else
    {
        Serial.println("OK");
    }
}

void trainModel()
{
    Serial.println("Mode 2: Training using received audio.");

    // Check that all three datasets have been collected
    if (!datasetsFull())
    {
        Serial.println("ERROR: Datasets are not complete.");
        return;
    }

    Serial.println("Starting training");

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
                int currentBatchSize = batch.size();

                float batchLoss = network.trainBatch(batch);

                totalLoss += batchLoss * currentBatchSize;
                samplesProcessed += currentBatchSize;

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

        // Calculate average training loss
        float averageLoss = totalLoss / samplesProcessed;

        Serial.print("Epoch ");
        Serial.print(epoch + 1);
        Serial.print("/");
        Serial.println(EPOCHS);

        Serial.print("Training Loss: ");
        Serial.println(averageLoss, 6);

        // Evaluate on the validation dataset after each epoch
        if (ENABLE_VALIDATION)
        {
            EvaluationMetrics validationMetrics =
                evaluateDataset(network, VAL_X, VAL_Y, N_VAL);

            Serial.print("Validation Loss: ");
            Serial.println(validationMetrics.loss, 6);

            Serial.print("Validation Accuracy: ");
            Serial.print(validationMetrics.accuracy * 100.0f, 2);
            Serial.println("%");
        }
    }

    // Evaluate on the test dataset only after training is finished
    Serial.println("Training completed.");
    Serial.println("Evaluating test dataset...");

    EvaluationMetrics testMetrics =
        evaluateDataset(network, TEST_X, TEST_Y, N_TEST);

    Serial.print("Test Loss: ");
    Serial.println(testMetrics.loss, 6);

    Serial.print("Test Accuracy: ");
    Serial.print(testMetrics.accuracy * 100.0f, 2);
    Serial.println("%");

    Serial.println("TRAINING_DONE");
}

#endif
// Mode 3: Federated learning
#if OPERATING_MODE == MODE_FEDERATED

void trainModel()
{
    Serial.println("Mode 3: Federated learning.");
#if FEDERATED_ROLE == BOARD_A
    Serial.println("Board A");
#else
    Serial.println("Board B");
#endif

    network.setWeights(INITIAL_WEIGHTS); // both boards start from the same weights
    commsBegin();                        // start Bluetooth

    float mine[N_WEIGHTS];
    float average[N_WEIGHTS];

    for (int round = 1; round <= ROUNDS; round++)
    {
        // Train on the own clips
        trainEpochs(LOCAL_EPOCHS, ROUNDS * LOCAL_EPOCHS);
        network.getWeights(mine);

        // Exchange the weights with the other board
        bool ok;
#if FEDERATED_ROLE == BOARD_A
        Serial.print("Round ");
        Serial.println(round);
        ok = commsExchange(round, mine, average); // A: fetch, avg, send back
#else
        commsPublish(mine, round); // B: send weights, wait for the avg
        ok = commsWaitForAverage(round, average);
#endif
        if (!ok)
        {
            Serial.println("Exchange failed, stopping.");
            break;
        }

        // Continue with the avg
        network.setWeights(average);
#if FEDERATED_ROLE == BOARD_A
        printTestResult(); // accuracy of the averaged model after this round
#endif
    }

    Serial.println("TRAINING_DONE");
}

#endif

// Arduino setup and main loop
void setup()
{ // this function is arduino specific and be called automatically
    Serial.begin(SERIAL_BAUD_RATE);

    Serial.println("Neural network ready.");

#if OPERATING_MODE == MODE_FEDERATED && FEDERATED_ROLE == BOARD_B
    // Board B runs without a computer, so it starts by itself
    trainModel();
#else
    Serial.println("Send START to begin training.");
#endif
}

void loop() // this function is arduino specific and be called automatically
{
#if OPERATING_MODE == MODE_RAW_AUDIO

    if (Serial.available() > 0)
    {
        String command = Serial.readStringUntil('\n');
        command.trim();

        if (command.startsWith("REC,"))
        {
            handleRecording(command);
        }
        else if (command == "START")
        {
            trainModel();
        }
    }

#else

    if (Serial.available() > 0)
    {
        String command = Serial.readStringUntil('\n');
        command.trim();

        if (command == "START")
        {
            trainModel();
        }
    }

#endif
}