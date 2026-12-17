#ifndef CONFIG_H
#define CONFIG_H

// Operating modes
#define MODE_EMBEDDED_DATASET 1
#define MODE_RAW_AUDIO 2
#define MODE_FEDERATED 3

// Select the mode to compile and upload
#define OPERATING_MODE MODE_EMBEDDED_DATASET

// Federated learning (mode 3): Select which board before uploading
#define BOARD_A 1
#define BOARD_B 2
#define FEDERATED_ROLE BOARD_A

// Network architecture
constexpr int INPUT_SIZE = 32;
constexpr int HIDDEN_SIZE = 8;
constexpr int OUTPUT_SIZE = 3;

// Training parameters
constexpr float LEARNING_RATE = 0.01f;
constexpr int EPOCHS = 30;
constexpr int BATCH_SIZE = 8;

// Federated learning: rounds of local training, each followed by an exchange of weights
constexpr int ROUNDS = 6;
constexpr int LOCAL_EPOCHS = 3;

// Option to enable or disable validation after each training epoch
constexpr bool ENABLE_VALIDATION = true;

// Hardware / communication
constexpr unsigned long SERIAL_BAUD_RATE = 115200;

#endif // CONFIG_H
