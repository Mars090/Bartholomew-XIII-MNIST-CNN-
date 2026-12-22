# Bartholomew XIII: a CNN from scratch

A convolutional neural network written from first principles in Python and NumPy that classifies handwritten digits from MNIST. Every layer, including convolution, implements its own forward and backward pass. No TensorFlow or PyTorch is used for the network itself.

**Result:** 95.02% accuracy on a balanced MNIST test set (100 images per digit) after 40 epochs.

![Training and validation accuracy](Accuracy%20vs%20Epoch%20graph.png)

## What I built

- **Convolution layer** with forward pass by cross-correlation and backward pass for kernel, bias and input gradients
- **Dense, reshape and sigmoid layers**, each with its own gradient
- **Training loop** with mean squared error loss and gradient descent
- **Save and load** of every layer's weights to a single `.npz` file
- **Tkinter GUI** that shows the network's predictions on 20 random test digits

## Architecture

| Layer | Output |
|---|---|
| Input | 1 × 28 × 28 |
| Convolution, 8 filters, 3 × 3 + sigmoid | 8 × 26 × 26 |
| Convolution, 16 filters, 3 × 3 + sigmoid | 16 × 24 × 24 |
| Flatten | 9216 |
| Dense + sigmoid | 200 |
| Dense + sigmoid | 10 |

Trained for 40 epochs at learning rate 0.1 on a balanced subset of 100 images per digit. Training takes about 10 hours, which is the cost of doing convolution in plain NumPy.

![Sample predictions](Test%20Output.png)

## Run it

Python 3.11 with `numpy`, `h5py` and `matplotlib` (plus `keras`, used only for one-hot labels in `CNN.py`). `MNISTdata.hdf5` is in the repo, and its path is set in `model.py`.

```bash
python CNN.py           # train from scratch (about 10 hours), save weights.npz, print test accuracy
python test.py          # load weights.npz, print accuracy on 1,000 balanced test images, show 20 predictions
python test.py --all    # accuracy on all 10,000 test images (about 40 minutes in pure NumPy)
python gui.py           # enter a seed to see predictions on 20 random test digits
```

`test.py` and `gui.py` need `weights.npz`, so run `CNN.py` once first.

## Files

| File | Purpose |
|---|---|
| `CNN.py` | Loads data, trains, saves the weights and tests |
| `model.py` | Network architecture, file paths and data loading shared by every script |
| `layer.py` | Base class every layer extends |
| `convolution.py`, `correlate.py` | Convolution layer and the 2D correlation it uses |
| `dense.py`, `reshape.py`, `sigmoid.py` | Other layers |
| `losses.py` | Mean squared error and its derivative |
| `network.py` | Runs layers forward, trains with backpropagation, saves and loads weights |
| `test.py`, `gui.py` | Evaluation and GUI, both using the trained NumPy network |
| `MNISTdata.hdf5` | MNIST data |
| `weights.npz` | Trained weights, written by `CNN.py` |
| `TRAINED MODEL.h5` | Older Keras model, no longer used by any script |
