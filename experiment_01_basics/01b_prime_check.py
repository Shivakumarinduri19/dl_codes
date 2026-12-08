# Experiment 1b: Check whether a given number is prime or not
# Code from DL Lab Manual

a = int(input("Enter a number: "))
flag = 0
for i in range(2, a):
    if a % i == 0:
        flag = 1
if flag == 0 and a > 1:
    print("Prime number")
else:
    print("Not a prime number")