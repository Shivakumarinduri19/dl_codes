# Experiment 11: Implement a python program to train a denoising autoencoder
# to recover clean images from noisy inputs.
# Code from DL Lab Manual

import tensorflow as tf, matplotlib.pyplot as plt
from tensorflow.keras import layers, Model
from tensorflow.keras.datasets import fashion_mnist

(x_train, _), (x_test, _) = fashion_mnist.load_data()
x_train = (x_train / 255.0)[..., None]
x_test = (x_test / 255.0)[..., None]

x_train_n = tf.clip_by_value(x_train + 0.2 * tf.random.normal(x_train.shape), 0, 1)
x_test_n = tf.clip_by_value(x_test + 0.2 * tf.random.normal(x_test.shape), 0, 1)

class DAE(Model):
    def __init__(self):
        super().__init__()
        self.encoder = tf.keras.Sequential([
            layers.Input((28, 28, 1)),
            layers.Conv2D(16, 3, 2, 'same', activation='relu'),
            layers.Conv2D(8, 3, 2, 'same', activation='relu')
        ])
        self.decoder = tf.keras.Sequential([
            layers.Conv2DTranspose(8, 3, 2, 'same', activation='relu'),
            layers.Conv2DTranspose(16, 3, 2, 'same', activation='relu'),
            layers.Conv2D(1, 3, padding='same', activation='sigmoid')
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))

ae = DAE()
ae.compile(optimizer='adam', loss='mse')
ae.fit(x_train_n, x_train, epochs=10, shuffle=True,
       validation_data=(x_test_n, x_test))

decoded = ae(x_test_n).numpy()

plt.figure(figsize=(20, 4))
for i in range(10):
    plt.subplot(2, 10, i + 1)
    plt.imshow(tf.squeeze(x_test_n[i]), cmap='gray')
    plt.axis('off')
    plt.title("original + noise")
    plt.subplot(2, 10, i + 11)
    plt.imshow(tf.squeeze(decoded[i]), cmap='gray')
    plt.axis('off')
    plt.title("reconstructed")
plt.show()