# All shared settings (classes, network, training) in one place.

DATA_DIR = "data/processed"  # board_A.npz, board_B.npz, val.npz, test.npz

# Class order = label numbers 0, 1, 2 (same one-hot order as prepare_data.py)
CLASS_NAMES = ["piano", "dist_guitar", "other"]

# Network: 32 features -> hidden layer -> 3 classes (N_FEATURES must match N_MEL in features.py)
N_FEATURES = 32
N_HIDDEN = 16
N_CLASSES = 3
LAYER_SIZES = [N_FEATURES, N_HIDDEN, N_CLASSES]
ACTIVATION = "relu"

# Training
LEARNING_RATE = 0.01
EPOCHS = 30
BATCH_SIZE = 1
SEED = 0
