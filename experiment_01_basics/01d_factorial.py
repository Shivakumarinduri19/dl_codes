# Experiment 1d: Print Factorial of a number
# Code from DL Lab Manual

a = int(input("Enter a number: "))
fact = 1
for i in range(1, a + 1):
    fact = fact * i
print("Factorial =", fact)