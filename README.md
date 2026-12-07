# Federated Instrument Recognition on Arduino

Two Arduino Nano 33 BLE Sense boards each hear one instrument plus background noise,
train a small neural network locally on the device, and average their weights
(federated learning) so both boards recognize all three classes:
piano, distorted guitar and other.

Team: Ákos Bednár, Luna Ferreira, Paolo Totaro

## Folders

- data/: datasets and how to get them (see data/README.md)
- python/: data preparation, features, NumPy model, export for the board
- notebooks/: model_selection.ipynb, the experiments that justify every model setting
- firmware/device_training/: the Arduino sketch (network, training, data)
- results/: figures, reference_model.npz, feature check output

## How to run

1. `pip install -r requirements.txt`
2. Download the datasets as described in data/README.md.
3. `python python/make_small_dataset.py` then `python python/prepare_data.py`
4. Open notebooks/model_selection.ipynb, run all, write the chosen values in
   python/config.py, run all again (saves results/reference_model.npz).
5. `python python/export_features.py` writes firmware/device_training/training_data.h
6. Open firmware/device_training in the Arduino IDE (board: Arduino Nano 33 BLE,
   package: Arduino Mbed OS Nano Boards).
