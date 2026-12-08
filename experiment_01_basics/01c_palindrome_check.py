# Experiment 1c: Check whether a given string is palindrome or not
# Code from DL Lab Manual

a = input("Enter a string: ")
rev = a[::-1]
if a == rev:
    print("Palindrome")
else:
    print("Not Palindrome")