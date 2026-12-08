# Experiment 10: Implement a python program to train an autoencoder to
# reconstruct Fashion-MNIST images
# Code from DL Lab Manual

import tensorflow as tf, numpy as np, matplotlib.pyplot as plt
from tensorflow.keras import layers, Model
from tensorflow.keras.datasets import fashion_mnist

(x_train, _), (x_test, _) = fashion_mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

class AE(Model):
    def __init__(self):
        super().__init__()
        self.encoder = tf.keras.Sequential([layers.Flatten(),
                                            layers.Dense(64, activation='relu')])
        self.decoder = tf.keras.Sequential([layers.Dense(28 * 28,
                                            activation='sigmoid'),
                                            layers.Reshape((28, 28))])

    def call(self, x):
        return self.decoder(self.encoder(x))

ae = AE()
ae.compile(optimizer='adam', loss='mse')
ae.fit(x_train, x_train, epochs=10, shuffle=True,
       validation_data=(x_test, x_test))

decoded = ae(x_test).numpy()

plt.figure(figsize=(20, 4))
for i in range(10):
    plt.subplot(2, 10, i + 1)
    plt.imshow(x_test[i], cmap='gray')
    plt.axis('off')
    plt.title("original")
    plt.subplot(2, 10, i + 11)
    plt.imshow(decoded[i], cmap='gray')
    plt.axis('off')
    plt.title("reconstructed")
plt.show()