# Federated Instrument Recognition on Arduino

Two Arduino Nano 33 BLE Sense boards each hear one instrument plus background noise,
train a small neural network locally on the device, and average their weights
(federated learning) so both boards recognize all three classes:
instrument 1, instrument 2 and other.

Team: Ákos Bednár, Luna Ferreira, Paolo Totaro
