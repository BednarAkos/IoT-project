# Federated Instrument Recognition on Arduino

Two Arduino Nano 33 BLE Sense boards each hear one instrument plus background noise,
train a small neural network (32 features, 8 hidden, 3 classes) on the device, and
average their weights over Bluetooth (federated learning, FedAvg). Both boards then
recognize all three classes: piano, distorted guitar and other.

Team: Ákos Bednár, Luna Ferreira, Paolo Totaro

## Folders

- data/: datasets and how to get them (see data/README.md)
- python/: data preparation, features, NumPy model, federated simulation, export for the boards
- notebooks/: model_selection.ipynb, the experiments behind the model settings
- firmware/device_training/: the Arduino sketch (network, training, Bluetooth)
- results/: outputs from the boards and the simulation

## Setup

1. `pip install -r requirements.txt`
2. Download the datasets as described in data/README.md.
3. `python python/make_small_dataset.py` then `python python/prepare_data.py`
4. Run notebooks/model_selection.ipynb, write the chosen values in python/config.py.
5. Open firmware/device_training in the Arduino IDE
   (board: Arduino Nano 33 BLE, package: Arduino Mbed OS Nano Boards).

## Modes

Choose the mode with `OPERATING_MODE` in firmware/device_training/Config.h.
Open the Serial Monitor at 115200 baud, type `START` to begin.

| Mode | What it does                                                                    | Test accuracy |
| ---- | ------------------------------------------------------------------------------- | ------------- |
| 1    | Train on the board with features stored in the sketch                           | 92.00%        |
| 2    | Train on the board from raw audio sent over USB, features computed on the board | 92.00%        |
| 3    | Federated learning with two boards over Bluetooth                               | 93.00%        |

Mode 1: run `python python/export_features.py`, then upload.

Mode 2: upload, then run `python python/propagation_to_device.py` (set the serial port inside the script).

Mode 3:

1. Run `python python/export_federated.py` (start weights and the data of each board).
2. Set `FEDERATED_ROLE BOARD_B` in Config.h, upload to board B, unplug it.
3. Set `FEDERATED_ROLE BOARD_A`, upload to board A, open the Serial Monitor.
4. Power board B from a charger, then type `START` for board A.

Board A prints the test accuracy of the averaged model after each of the 6 rounds.

## Results

- results/board_mode1.txt, results/board_mode2.txt, results/federated_board.txt: outputs from the boards
- results/federated_sim.txt: the same federated training in Python (93.3%)
