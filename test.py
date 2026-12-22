"""
Evaluates the from-scratch network on the MNIST test set and shows 20 predictions.

Needs the weights file written by CNN.py (weights.npz by default).

    python test.py                 # 1,000 balanced test images, like CNN.py
    python test.py --all           # all 10,000 test images (slow: pure NumPy)
    python test.py --seed 7        # a different set of 20 sample images
"""
import argparse
import os
import sys

import numpy as np  # i luh numpy
import matplotlib.pyplot as plt

from model import DATA_PATH, WEIGHTS_PATH, load_trained_network, load_test_images, balanced_indices, predict_digits

parser = argparse.ArgumentParser(description="Test Bartholomew XIII on MNIST")
parser.add_argument("--weights", default=WEIGHTS_PATH, help="weights file written by CNN.py")
parser.add_argument("--data", default=DATA_PATH, help="MNIST HDF5 file")
parser.add_argument("--seed", type=int, default=56, help="seed for the 20 sample images")
parser.add_argument("--all", action="store_true", help="evaluate on all 10,000 test images")
parser.add_argument("--no-plot", action="store_true", help="print accuracy only")
args = parser.parse_args()

if not os.path.exists(args.weights):
    sys.exit(f"No weights found at '{args.weights}'. Run 'python CNN.py' first to train and save them.")

network = load_trained_network(args.weights)
x_test, y_test = load_test_images(args.data)
print(f"Loaded weights from {args.weights}")

# Same balanced test set as CNN.py (100 images per digit) unless --all
idx = np.arange(len(y_test)) if args.all else balanced_indices(y_test, 100)
predictions = predict_digits(network, x_test[idx])
accuracy = np.mean(predictions == y_test[idx]) * 100
print(f"Test accuracy on {len(idx)} images: {accuracy:.2f}%")

if not args.no_plot:
    # IF YOU CHANGE THE SEED, YOU WILL GET DIFFERENT IMAGES
    rng = np.random.default_rng(args.seed)
    sample = rng.choice(len(y_test), size=20, replace=False)
    sample_preds = predict_digits(network, x_test[sample])

    plt.figure(figsize=(15, 8))
    for i, j in enumerate(sample):
        plt.subplot(4, 5, i + 1)
        plt.imshow(x_test[j, 0], cmap='gray')
        plt.title(f"True: {y_test[j]}\nPred: {sample_preds[i]}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()
