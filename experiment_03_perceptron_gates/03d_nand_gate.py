# Experiment 3d: Implement a NAND gate using a single-layer perceptron with supervised learning
# Code from DL Lab Manual

lr = float(input("Enter learning rate: "))
bias = float(input("Enter bias input: "))
w1, w2, wb = map(float, input("Enter initial weights (var1, var2, bias): ").split())
max_epochs = int(input("Enter maximum epochs: "))

# NAND gate dataset (x1, x2, target)
data = [
    [0, 0, 1],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0]
]

epoch = 1
while epoch <= max_epochs:
    print(f"Epoch {epoch}")
    total_error = 0
    for x1, x2, target in data:
        activation = w1 * x1 + w2 * x2 + wb * bias
        pred = 1 if activation >= 0 else 0
        error = target - pred
        total_error += abs(error)
        w1 += lr * error * x1
        w2 += lr * error * x2
        wb += lr * error * bias
        print(f"Updated weights: {w1:.2f}, {w2:.2f}, {wb:.2f}")
    if total_error == 0:
        print("Converged!")
        break
    epoch += 1

print("\nFinal Weights:")
print(f"w1: {w1:.2f}, w2: {w2:.2f}, wb: {wb:.2f}")