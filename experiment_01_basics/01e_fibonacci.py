# Experiment 1e: Print Fibonacci Series upto a given range
# Code from DL Lab Manual

a = int(input("Enter range: "))
x = 0
y = 1
count = 0
print("Fibonacci series:")
while count < a:
    print(x, end=" ")
    z = x + y
    x = y
    y = z
    count = count + 1