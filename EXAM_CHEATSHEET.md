# DL Lab Exam - 1-Page Cheatsheet

## PERCEPTRON GATES
```python
# Weight update (memorize this pattern)
activation = w1*x1 + w2*x2 + wb*bias
pred = 1 if activation >= 0 else 0
error = target - pred
w1 += lr * error * x1
w2 += lr * error * x2
wb += lr * error * bias
```

| Gate | Truth Table | Separable? |
|------|-------------|------------|
| AND  | 0,0,0,1     | ✅ |
| OR   | 0,1,1,1     | ✅ |
| NOT  | 1,0         | ✅ |
| NAND | 1,1,1,0     | ✅ |
| NOR  | 1,0,0,0     | ✅ |
| XOR  | 0,1,1,0     | ❌ (needs 2 layers) |

---

## CNN MNIST
```python
model = Sequential([
    Conv2D(32, 5, padding='same', activation='relu', input_shape=(28,28,1)),
    Conv2D(32, 5, padding='same', activation='relu'),
    MaxPool2D(), Dropout(0.25),
    Conv2D(64, 3, padding='same', activation='relu'),
    Conv2D(64, 3, padding='same', activation='relu'),
    MaxPool2D(2,2), Dropout(0.25),
    Flatten(), Dense(128, 'relu'), Dropout(0.5),
    Dense(10, 'softmax')
])
compile: RMSprop, categorical_crossentropy, metrics=['acc']
data: x/255 → [...,None], y → one_hot(10)
```

---

## CNN CIFAR-10
```python
model = Sequential([
    Conv2D(32, 3, 'relu', input_shape=(32,32,3)),
    MaxPooling2D(2,2),
    Conv2D(64, 3, 'relu'), MaxPooling2D(2,2),
    Conv2D(64, 3, 'relu'),
    Flatten(), Dense(64, 'relu'), Dense(10)  # logits!
])
compile: adam, SparseCategoricalCrossentropy(from_logits=True)
data: x/255, y stays integer (0-9)
```

---

## RNN (LSTM/GRU) - IMDB
```python
vocab=10000, maxlen=200
x = pad_sequences(imdb.load_data(num_words=vocab)[0], maxlen=maxlen)

# LSTM
Sequential([Embedding(vocab, 128, input_length=maxlen),
            LSTM(64), Dense(64, 'relu'), Dense(1, 'sigmoid')])

# GRU - just replace LSTM(64) with GRU(64)
compile: adam, binary_crossentropy, epochs=5, batch=64, val_split=0.2
```

---

## LOSS FUNCTION QUICK REFERENCE
| Task | Labels | Loss |
|------|--------|------|
| Multi-class | One-hot | `categorical_crossentropy` |
| Multi-class | Integers | `sparse_categorical_crossentropy` |
| Binary | 0/1 | `binary_crossentropy` |
| Regression | Continuous | `mse` / `mae` |

---

## KEY DIFFERENCES TO MEMORIZE
- **MNIST**: 28×28×1, one-hot labels, categorical_crossentropy
- **CIFAR-10**: 32×32×3, integer labels, sparse_categorical_crossentropy + from_logits=True
- **LSTM vs GRU**: LSTM=3 gates, GRU=2 gates, GRU faster
- **Perceptron**: Only linearly separable gates (XOR needs multi-layer)
- **Dropout**: Prevents overfitting (0.25 after pool, 0.5 before output)