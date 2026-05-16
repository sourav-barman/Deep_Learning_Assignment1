"""activations.py — Activation functions and their derivatives (NumPy only)."""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def sigmoid_prime(z):
    s = sigmoid(z)
    return s * (1.0 - s)

def tanh_fn(z):
    return np.tanh(z)

def tanh_prime(z):
    return 1.0 - np.tanh(z) ** 2

def relu_fn(z):
    return np.maximum(0.0, z)

def relu_prime(z):
    return (z > 0.0).astype(float)

def lrelu_fn(z, alpha=0.01):
    return np.where(z > 0, z, alpha * z)

def lrelu_prime(z, alpha=0.01):
    return np.where(z > 0, 1.0, alpha)

def linear_fn(z):
    return z

def linear_prime(z):
    return np.ones_like(z)

def softmax_fn(z):
    e = np.exp(z - z.max(axis=0, keepdims=True))
    return e / e.sum(axis=0, keepdims=True)

ACT_MAP = {
    'sigmoid':    (sigmoid,  sigmoid_prime),
    'tanh':       (tanh_fn,  tanh_prime),
    'relu':       (relu_fn,  relu_prime),
    'leaky_relu': (lrelu_fn, lrelu_prime),
    'linear':     (linear_fn,linear_prime),
}
