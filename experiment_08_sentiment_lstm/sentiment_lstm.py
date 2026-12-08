# Experiment 8: Train a sentiment analysis model on IMDB dataset, use RNN
# layers with LSTM
# Code from DL Lab Manual

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Only use top 10,000 most frequent words
vocab_size = 10000
max_length = 200

(x_train, y_train), (x_test, y_test) = keras.datasets.imdb.load_data(num_words=vocab_size)

# Pad sequences so all reviews are same length
x_train = keras.preprocessing.sequence.pad_sequences(x_train, maxlen=max_length)
x_test = keras.preprocessing.sequence.pad_sequences(x_test, maxlen=max_length)

print("Training samples:", len(x_train))
print("Test samples:", len(x_test))

# Build model
model_lstm = keras.Sequential([
    layers.Embedding(vocab_size, 128, input_length=max_length),
    layers.LSTM(64),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model_lstm.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_lstm = model_lstm.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)

loss, acc = model_lstm.evaluate(x_test, y_test)
print("LSTM Test Accuracy:", acc)