# Experiment 12: Implement a python program to use an autoencoder to detect
# anomalies in ECG data via reconstruction error
# Code from DL Lab Manual

import tensorflow as tf, numpy as np, pandas as pd, matplotlib.pyplot as plt
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

df = pd.read_csv('http://storage.googleapis.com/download.tensorflow.org/data/ecg.csv', header=None).values
x, y = df[:, :-1], df[:, -1].astype(bool)

xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=21)

mn, mx = xtr.min(), xtr.max()
xtr, xte = (xtr - mn) / (mx - mn), (xte - mn) / (mx - mn)
xtr, xte = tf.cast(xtr, tf.float32), tf.cast(xte, tf.float32)

normal_tr, normal_te, anom_te = xtr[ytr], xte[yte], xte[~yte]

class AD(Model):
    def __init__(self):
        super().__init__()
        self.encoder = tf.keras.Sequential([
            layers.Dense(32, activation='relu'),
            layers.Dense(16, activation='relu'),
            layers.Dense(8, activation='relu')
        ])
        self.decoder = tf.keras.Sequential([
            layers.Dense(16, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(140, activation='sigmoid')
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))

ae = AD()
ae.compile(optimizer='adam', loss='mae')

h = ae.fit(normal_tr, normal_tr, epochs=20, batch_size=512,
           validation_data=(xte, xte), shuffle=True)

plt.plot(h.history["loss"], label="Training Loss")
plt.plot(h.history["val_loss"], label="Validation Loss")
plt.legend()
plt.show()

train_loss = tf.keras.losses.mae(ae(normal_tr), normal_tr)
threshold = np.mean(train_loss) + np.std(train_loss)

preds = tf.math.less(tf.keras.losses.mae(ae(xte), xte), threshold)

print("Threshold:", threshold)
print("Accuracy =", accuracy_score(yte, preds))
print("Precision =", precision_score(yte, preds))
print("Recall =", recall_score(yte, preds))