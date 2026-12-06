#ifndef CONFIG_H
#define CONFIG_H

// Network architecture
constexpr int INPUT_SIZE = 64;
constexpr int HIDDEN_SIZE = 32;
constexpr int OUTPUT_SIZE = 3;

// Training parameters
constexpr float LEARNING_RATE = 0.001f;
constexpr int EPOCHS = 100;
constexpr int BATCH_SIZE = 16;

// Hardware / communication
constexpr unsigned long SERIAL_BAUD_RATE = 115200;

#endif // CONFIG_H