# DL Lab Codes

This repository contains all the code implementations from the Deep Learning Lab Manual. The experiments cover fundamental concepts from basic Python programming to advanced deep learning architectures.

## Experiments

### Experiment 1: Basic Python Programs
- `01a_add_two_numbers.py` - Add two numbers
- `01b_prime_check.py` - Check if a number is prime
- `01c_palindrome_check.py` - Check if a string is palindrome
- `01d_factorial.py` - Calculate factorial of a number
- `01e_fibonacci.py` - Print Fibonacci series

### Experiment 2: Neural Prediction - Forward Propagation
- `02a_single_input_single_output.py` - Single input, single output neuron
- `02b_multiple_input_single_output.py` - Multiple inputs, single output neuron
- `02c_single_input_multiple_output.py` - Single input, multiple output neurons
- `02d_multiple_input_multiple_output.py` - Multiple inputs, multiple output neurons

### Experiment 3: Perceptron Logic Gates
- `03a_and_gate.py` - AND gate using perceptron
- `03b_or_gate.py` - OR gate using perceptron
- `03c_not_gate.py` - NOT gate using perceptron
- `03d_nand_gate.py` - NAND gate using perceptron
- `03e_nor_gate.py` - NOR gate using perceptron
- `03f_xor_gate.py` - XOR gate using NAND gates combination

### Experiment 4: CNN for MNIST Digit Classification
- `cnn_mnist.py` - CNN implementation using TensorFlow/Keras

### Experiment 5: CNN for CIFAR-10 Image Classification
- `cnn_cifar10.py` - CNN implementation using TensorFlow/Keras

### Experiment 6: Generative Adversarial Network (GAN)
- `gan_cifar10.py` - GAN implementation using PyTorch for CIFAR-10

### Experiment 7: NLP Chatbot
- `nlp_chatbot.py` - Simple chatbot using TensorFlow/Keras

### Experiment 8: Sentiment Analysis with LSTM
- `sentiment_lstm.py` - IMDB sentiment analysis using LSTM

### Experiment 9: Sentiment Analysis with GRU
- `sentiment_gru.py` - IMDB sentiment analysis using GRU

### Experiment 10: Autoencoder for Fashion-MNIST
- `autoencoder_fashion_mnist.py` - Basic autoencoder for image reconstruction

### Experiment 11: Denoising Autoencoder
- `denoising_autoencoder.py` - Denoising autoencoder for Fashion-MNIST

### Experiment 12: Anomaly Detection in ECG Data
- `anomaly_detection_ecg.py` - Autoencoder-based anomaly detection

## Requirements

```
tensorflow>=2.10.0
torch>=1.13.0
torchvision>=0.14.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
pandas>=1.4.0
scikit-learn>=1.1.0
```

Install with:
```bash
pip install -r requirements.txt
```

## Usage

Run any experiment directly:
```bash
python experiment_01_basics/01a_add_two_numbers.py
python experiment_04_cnn_mnist/cnn_mnist.py
python experiment_06_gan_cifar10/gan_cifar10.py
```

Note: Some experiments require GPU for faster training (especially GAN and CNN experiments).