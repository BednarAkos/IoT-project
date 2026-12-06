# Checks on the laptop if the features separate piano, guitar and other.
# Trains a logistic regression on board A + B and tests it on the validation set.
# This is only a check of the features, the real model is trained on the Arduino.

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

from features import features

a = np.load("data/processed/board_A.npz")
b = np.load("data/processed/board_B.npz")
val = np.load("data/processed/val.npz")

train_clips = np.concatenate([a["X"], b["X"]])
# sklearn wants class numbers, so turn the one-hot labels back into 0, 1, 2
train_labels = np.argmax(np.concatenate([a["y"], b["y"]]), axis=1)
val_labels = np.argmax(val["y"], axis=1)

for with_std in (False, True):
    train_data = np.array([features(x, with_std) for x in train_clips])
    val_data = np.array([features(x, with_std) for x in val["X"]])
    print("\nfeatures per clip:", np.shape(train_data)[1])

    scaler = StandardScaler().fit(train_data)
    model = LogisticRegression(max_iter=1000)
    model.fit(scaler.transform(train_data), train_labels)

    predicted = model.predict(scaler.transform(val_data))
    print("validation accuracy: %.1f %%" % (np.mean(predicted == val_labels) * 100))
    print("confusion matrix (rows = true piano, guitar, other):")
    print(confusion_matrix(val_labels, predicted))
