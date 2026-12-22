"""
Shared pieces for training (CNN.py) and the demos (test.py, gui.py):
the network architecture, file paths and data loading.
"""
import h5py
import numpy as np

from network import NN
from dense import Dense
from convolution import Convolution
from sigmoid import Sigmoid
from reshape import Reshape

NUM_CLASSES = 10   # Digits 0-9
NUM_NODES = 200    # Neurons in the fully connected hidden layer

DATA_PATH = 'MNISTdata.hdf5'   # MNIST train and test arrays
WEIGHTS_PATH = 'weights.npz'   # Written by CNN.py after training


def build_network():
    """Returns an untrained network with the Bartholomew XIII architecture."""
    return NN([
        # Convolution layer: input shape (channels=1, 28x28), 3x3 filters, 8 filters
        Convolution((1, 28, 28), 3, 8),
        Sigmoid(),
        # Second convolution: input channels=8, 3x3 filters, 16 filters
        Convolution((8, 26, 26), 3, 16),
        Sigmoid(),
        # Flatten for the dense layers
        Reshape((16, 24, 24), (16 * 24 * 24, 1)),
        # Fully connected hidden layer
        Dense(16 * 24 * 24, NUM_NODES),
        Sigmoid(),
        # Output layer, one neuron per digit
        Dense(NUM_NODES, NUM_CLASSES),
        Sigmoid()
    ])


def load_trained_network(weights_path=WEIGHTS_PATH):
    """Builds the network and loads the weights saved by CNN.py."""
    network = build_network()
    network.load(weights_path)
    return network


def load_test_images(data_path=DATA_PATH):
    """Returns MNIST test images as (n, 1, 28, 28) and labels as (n,)."""
    with h5py.File(data_path, 'r') as f:
        x_test = np.float32(f['x_test'][:])
        y_test = np.int32(f['y_test'][:, 0])
    return x_test.reshape(-1, 1, 28, 28), y_test


def balanced_indices(labels, per_class):
    """First `per_class` indices of each digit, matching how CNN.py builds its test set."""
    return np.hstack([np.where(labels == d)[0][:per_class] for d in range(NUM_CLASSES)])


def predict_digits(network, images):
    """Predicted digit for each image in an array of shape (n, 1, 28, 28)."""
    return np.array([int(np.argmax(network.predict(x))) for x in images])
