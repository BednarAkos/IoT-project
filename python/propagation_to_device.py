
import serial
import numpy as np
import time
from pathlib import Path

# Configuration
# ==========================================

SERIAL_PORT = "COM13"       # Change to your Arduino port
BAUD_RATE = 115200

N_RECORDINGS = 1050
N_SAMPLES = 16000

# Load dataset
# ==========================================

def load_dataset():

    exports_dir = Path(__file__).resolve().parent / "exports"
    X = np.load(exports_dir / "all_x.npy")
    y = np.load(exports_dir / "all_y.npy")

    if X.shape != (N_RECORDINGS, N_SAMPLES):
        raise ValueError(f"Unexpected audio shape: {X.shape}")

    if y.shape != (N_RECORDINGS,):
        raise ValueError(f"Unexpected label shape: {y.shape}")

    if X.dtype != np.int16:
        raise ValueError(f"Expected int16 audio, got {X.dtype}")
    
    print("Dataset loaded successfully.")
    print("Audio shape:", X.shape)
    print("Label shape:", y.shape)
    print("Labels present:", np.unique(y))
    return X, y

# Serial communication
# ==========================================

def connect_arduino():

    arduino = serial.Serial(
        SERIAL_PORT,
        BAUD_RATE,
        timeout=10,
        write_timeout=10
    )

    # Arduino may reset when serial connection opens
    time.sleep(2)

    return arduino

# Send one recording
# ==========================================

def send_recording(arduino, audio, label, i):

    # Send recording metadata
    header = f"REC,{int(label)},{N_SAMPLES}\n"
    arduino.write(header.encode("ascii"))

    # Wait for Arduino READY
    response = arduino.readline().decode("ascii").strip()

    if response != "READY":
        raise RuntimeError(f"Arduino not ready: {response}")

    # Send audio data
    payload = np.asarray(audio, dtype="<i2").tobytes()

    arduino.write(payload)
    arduino.flush()

    # Wait for Arduino response
    response = arduino.readline().decode("ascii").strip()

    if response == "OK":
        print("Recording successfully received by Arduino.")
        print("Number of recordings sent:", i + 1, "out of", N_RECORDINGS)
        return True

    elif response == "FULL":
        print("Recording successfully received by Arduino.")
        print("Number of recordings sent:", i + 1, "out of", N_RECORDINGS)
        print("Arduino dataset is full.")
        return False

    else:
        raise RuntimeError(f"Unexpected Arduino response: {response}")

# Main program
# ==========================================

def main():

    X, y = load_dataset()
    arduino = connect_arduino()

    try:

        for i in range(len(X)):

            print(f"Sending recording {i + 1}/{len(X)}")

            success = send_recording(arduino, X[i], y[i], i)

            if not success:
                print("Arduino dataset is full. Stopping transmission.")
                break

        else:
            print("Source dataset exhausted.")
        # Start training on the Arduino
        print("Starting Arduino training...")
        arduino.write(b"START\n")
        arduino.flush()

        # Wait for training to finish
        while True:
            response = arduino.readline().decode("ascii").strip()

            if response == "TRAINING_DONE":
                print("Training and evaluation completed!")
                break

            elif response.startswith("ERROR"):
                raise RuntimeError(response)

            elif response:
                print(response)

    finally:
        arduino.close()
    # Removed redundant finally block


if __name__ == "__main__":
    main()
