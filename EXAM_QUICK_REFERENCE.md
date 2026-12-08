# DL Lab Exam Quick Reference

---

## 🔴 PERCEPTRON LOGIC GATES (Experiment 3)

### Core Perceptron Algorithm
```python
activation = w1*x1 + w2*x2 + wb*bias
pred = 1 if activation >= 0 else 0
error = target - pred
w1 += lr * error * x1
w2 += lr * error * x2
wb += lr * error * bias
```

### Gate Truth Tables

| Gate | (0,0) | (0,1) | (1,0) | (1,1) | Linearly Separable? |
|------|-------|-------|-------|-------|---------------------|
| AND  | 0     | 0     | 0     | 1     | ✅ Yes |
| OR   | 0     | 1     | 1     | 1     | ✅ Yes |
| NOT  | 1     | 0     | -     | -     | ✅ Yes |
| NAND | 1     | 1     | 1     | 0     | ✅ Yes |
| NOR  | 1     | 0     | 0     | 0     | ✅ Yes |
| XOR  | 0     | 1     | 1     | 0     | ❌ No (needs multi-layer) |

### Key Points for Exam
- **AND/OR/NOT/NAND/NOR**: Single perceptron converges
- **XOR**: NOT linearly separable → requires multi-layer (NAND combination)
- **Convergence**: When `total_error == 0` for all training samples
- **Learning rate**: Typical values 0.1, 0.01
- **Bias**: Usually set to 1

### Sample Test Inputs (from lab manual)
```
AND: lr=0.1, bias=1, weights=0 0 0, epochs=20 → Final: w1=0.20, w2=0.10, wb=-0.20
OR:  lr=0.1, bias=1, weights=0 0 0, epochs=100 → Final: w1=0.10, w2=0.10, wb=-0.10
NOT: lr=0.1, bias=1, weights=0 0, epochs=100 → Final: w1=-0.10, wb=0.00
```

---

## 🟢 CNN - MNIST (Experiment 4)

### Architecture
```
Conv2D(32, 5×5, same, ReLU) → Conv2D(32, 5×5, same, ReLU) → MaxPool2D
→ Dropout(0.25)
→ Conv2D(64, 3×3, same, ReLU) → Conv2D(64, 3×3, same, ReLU) → MaxPool2D(2,2)
→ Dropout(0.25)
→ Flatten → Dense(128, ReLU) → Dropout(0.5) → Dense(10, Softmax)
```

### Key Configurations
- **Input**: (28, 28, 1) - grayscale
- **Optimizer**: RMSprop(ε=1e-8)
- **Loss**: categorical_crossentropy (one-hot labels)
- **Batch size**: 64
- **Epochs**: 5 (with early stop at 99.5% train acc)
- **Validation split**: 0.1

### Data Preprocessing
```python
x_train = (x_train.astype("float32") / 255.0)[..., None]  # (N, 28, 28, 1)
y_train = tf.one_hot(y_train, depth=10)  # one-hot encoding
```

---

## 🟢 CNN - CIFAR-10 (Experiment 5)

### Architecture
```
Conv2D(32, 3×3, ReLU) → MaxPooling2D(2,2)
→ Conv2D(64, 3×3, ReLU) → MaxPooling2D(2,2)
→ Conv2D(64, 3×3, ReLU)
→ Flatten → Dense(64, ReLU) → Dense(10, logits)
```

### Key Configurations
- **Input**: (32, 32, 3) - RGB
- **Optimizer**: adam
- **Loss**: SparseCategoricalCrossentropy(from_logits=True)
- **Epochs**: 10
- **Validation**: test set (not split)

### Data Preprocessing
```python
x_train, x_test = x_train / 255.0, x_test / 255.0  # NO one-hot, labels are integers
```

---

## 🔵 RNN - LSTM (Experiment 8) & GRU (Experiment 9)

### Common Setup
```python
vocab_size = 10000
max_length = 200
(x_train, y_train), (x_test, y_test) = keras.datasets.imdb.load_data(num_words=vocab_size)
x_train = pad_sequences(x_train, maxlen=max_length)
x_test = pad_sequences(x_test, maxlen=max_length)
```

### LSTM Model
```python
Sequential([
    Embedding(vocab_size, 128, input_length=max_length),
    LSTM(64),
    Dense(64, ReLU),
    Dense(1, sigmoid)  # binary classification
])
```

### GRU Model (replace LSTM with GRU)
```python
Sequential([
    Embedding(vocab_size, 128, input_length=max_length),
    GRU(64),
    Dense(64, ReLU),
    Dense(1, sigmoid)
])
```

### Common Config
- **Optimizer**: adam
- **Loss**: binary_crossentropy
- **Epochs**: 5
- **Batch size**: 64
- **Validation split**: 0.2

### Key Difference LSTM vs GRU
| Feature | LSTM | GRU |
|---------|------|-----|
| Gates | 3 (forget, input, output) | 2 (reset, update) |
| Parameters | More | Fewer |
| Speed | Slower | Faster |
| Performance | Similar on most tasks | Similar on most tasks |

---

## 📝 EXAM TIPS

### Code Writing Questions
1. **Perceptron**: Write the weight update loop with activation, prediction, error
2. **CNN**: Define Sequential model with Conv2D, MaxPooling, Flatten, Dense
3. **RNN**: Embedding → LSTM/GRU → Dense(1, sigmoid)

### Theory Questions
- **Perceptron**: Linearly separable problems only
- **CNN**: Conv2D extracts features, Pooling reduces spatial dims, Dropout prevents overfitting
- **RNN**: LSTM/GRU handle vanishing gradients via gates
- **Loss functions**: 
  - Multi-class (one-hot): categorical_crossentropy
  - Multi-class (integers): sparse_categorical_crossentropy
  - Binary: binary_crossentropy

### Common Errors to Avoid
- ❌ Forgetting `[..., None]` for channel dimension in MNIST
- ❌ Using `categorical_crossentropy` with integer labels (use sparse version)
- ❌ Forgetting `from_logits=True` when last layer has no activation
- ❌ Not padding sequences for RNN (all must be same length)

---

## 🚀 QUICK RUN COMMANDS
```bash
# Gates (interactive input required)
python experiment_03_perceptron_gates/03a_and_gate.py

# CNN MNIST
python experiment_04_cnn_mnist/cnn_mnist.py

# CNN CIFAR-10
python experiment_05_cnn_cifar10/cnn_cifar10.py

# LSTM/GRU
python experiment_08_sentiment_lstm/sentiment_lstm.py
python experiment_09_sentiment_gru/sentiment_gru.py
```

---

**Good luck on your exam! 🎓**