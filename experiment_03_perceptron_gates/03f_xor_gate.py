# Experiment 3f: Implement an XOR gate using a single-layer perceptron with
# supervised learning using NAND gates
# Code from DL Lab Manual

w1, w2, b = 0.5, 0.5, -1

def activate(x):
    return 1 if x >= 0 else 0

def train_perceptron(inputs, desired_outputs, learning_rate, epochs):
    global w1, w2, b
    for epoch in range(epochs):
        total_error = 0
        for i in range(len(inputs)):
            A, B = inputs[i]
            target_output = desired_outputs[i]
            output = activate(w1 * A + w2 * B + b)
            error = target_output - output
            w1 += learning_rate * error * A
            w2 += learning_rate * error * B
            b += learning_rate * error
            total_error += abs(error)
        if total_error == 0:
            break

inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
desired_outputs = [1, 1, 1, 0]
learning_rate = 0.1
epochs = 100

mid1 = [0, 0, 0, 0]
mid2 = [0, 0, 0, 0]
mid3 = [0, 0, 0, 0]

train_perceptron(inputs, desired_outputs, learning_rate, epochs)
print(w1, w2, b)

for i in range(len(inputs)):
    A, B = inputs[i]
    output = activate(w1 * A + w2 * B + b)
    mid1[i] = output
    output = activate(w1 * A + w2 * mid1[i] + b)
    mid2[i] = output
    output = activate(w1 * mid1[i] + w2 * B + b)
    mid3[i] = output
    output = activate(w1 * mid2[i] + w2 * mid3[i] + b)
    print(f"Input: ({A}, {B}) Output: {output}")