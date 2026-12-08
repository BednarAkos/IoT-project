#ifndef CONFIG_H
#define CONFIG_H

// Operating modes
#define MODE_EMBEDDED_DATASET 1
#define MODE_RAW_AUDIO        2
#define MODE_FEDERATED        3

// Select the mode to compile and upload.
#define OPERATING_MODE MODE_EMBEDDED_DATASET

// Network architecture
constexpr int INPUT_SIZE = 32;
constexpr int HIDDEN_SIZE = 16;
constexpr int OUTPUT_SIZE = 3;

// Training parameters
constexpr float LEARNING_RATE = 0.001f;
constexpr int EPOCHS = 100;
constexpr int BATCH_SIZE = 16;

// Hardware / communication
constexpr unsigned long SERIAL_BAUD_RATE = 115200;

#endif // CONFIG_H
