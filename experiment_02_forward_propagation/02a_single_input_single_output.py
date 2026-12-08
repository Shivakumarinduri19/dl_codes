# Experiment 2a: Neural Prediction - Forward Propagation
# Single input neuron and Single output neuron
# Code from DL Lab Manual

# Weight of the connection
weight = 0.1

# Simple neural network function
def neural_network(input_value, weight):
    prediction = input_value * weight
    return prediction

# Input data (number of toes)
number_of_toes = [8.5, 9.5, 10, 9]

# Take one input datapoint
input_value = number_of_toes[0]

# Get prediction
pred = neural_network(input_value, weight)

# Output
print(pred)