# Experiment 3c: Implement a NOT gate using a single-layer perceptron with supervised learning
# Code from DL Lab Manual

lr = float(input("Enter learning rate: "))
bias = float(input("Enter bias input: "))
w1, wb = map(float, input("Enter initial weights (input, bias): ").split())
max_epochs = int(input("Enter maximum epochs: "))

# NOT gate dataset (x, target)
data = [
    [0, 1],
    [1, 0]
]

epoch = 1
while epoch <= max_epochs:
    print(f"\nEpoch {epoch}")
    total_error = 0
    for x, target in data:
        activation = w1 * x + wb * bias
        pred = 1 if activation >= 0 else 0
        error = target - pred
        total_error += abs(error)
        w1 += lr * error * x
        wb += lr * error * bias
        print(f"x={x}, target={target}, pred={pred}")
        print(f"Updated weights: w1={w1:.2f}, wb={wb:.2f}")
    if total_error == 0:
        print("Converged!")
        break
    epoch += 1

print("\nFinal Weights:")
print(f"w1: {w1:.2f}, wb: {wb:.2f}")