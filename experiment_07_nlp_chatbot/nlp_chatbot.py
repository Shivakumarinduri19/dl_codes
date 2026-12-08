# Experiment 7: Applying the Deep Learning Models in the field of Natural
# Language Processing - Chatbot
# Code from DL Lab Manual

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import random

# 1. Define intents
intents = {
    "greeting": {
        "patterns": ["Hi", "Hello", "Hey", "Good morning"],
        "responses": ["Hello!", "Hi there!", "Hey! How can I help?"]
    },
    "goodbye": {
        "patterns": ["Bye", "See you", "Goodbye"],
        "responses": ["Goodbye!", "See you later!", "Take care!"]
    },
    "thanks": {
        "patterns": ["Thanks", "Thank you", "That's helpful"],
        "responses": ["You're welcome!", "Happy to help!", "Anytime!"]
    }
}

# 2. Prepare training data
sentences = []
labels = []
label_names = list(intents.keys())

for idx, tag in enumerate(label_names):
    for pattern in intents[tag]["patterns"]:
        sentences.append(pattern)
        labels.append(idx)

# Convert to tensors (IMPORTANT for Keras 3)
X = tf.constant(sentences)
y = tf.constant(labels)

# 3. Text Vectorization
vectorizer = layers.TextVectorization(
    max_tokens=1000,
    output_sequence_length=10
)
vectorizer.adapt(X)

# 4. Build model
model = keras.Sequential([
    vectorizer,
    layers.Embedding(1000, 16),
    layers.GlobalAveragePooling1D(),
    layers.Dense(16, activation='relu'),
    layers.Dense(len(label_names), activation='softmax')
])

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# 5. Train
model.fit(X, y, epochs=200, verbose=0)
print("Training complete!")

# 6. Chat function
def chatbot():
    print("\nChatbot is running! (type 'quit' to exit)")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "quit":
            print("Bot: Goodbye!")
            break

        # Convert to tensor before prediction
        input_tensor = tf.constant([user_input])
        prediction = model.predict(input_tensor, verbose=0)
        predicted_index = np.argmax(prediction)
        tag = label_names[predicted_index]
        response = random.choice(intents[tag]["responses"])
        print("Bot:", response)

chatbot()