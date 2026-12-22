# Bartholomew XIII: a CNN from scratch

A convolutional neural network written from first principles in Python and NumPy that classifies handwritten digits from MNIST. Every layer, including convolution, implements its own forward and backward pass. No TensorFlow or PyTorch is used for the network itself.

**Result:** 95.02% accuracy on a balanced MNIST test set (100 images per digit) after 40 epochs.

![Training and validation accuracy](Accuracy%20vs%20Epoch%20graph.png)

## What I built

- **Convolution layer** with forward pass by cross-correlation and backward pass for kernel, bias and input gradients
- **Dense, reshape and sigmoid layers**, each with its own gradient
- **Training loop** with mean squared error loss and gradient descent
- **Tkinter GUI** that shows predictions on 20 random test digits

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

Python 3.11 with `numpy`, `h5py`, `matplotlib`, `keras` and `tensorflow`. Set the path to `MNISTdata.hdf5` at the top of each script.

```bash
python CNN.py    # train the from-scratch network (about 10 hours) and print test accuracy
python test.py   # quick demo: accuracy and 20 sample predictions from TRAINED MODEL.h5
python gui.py    # same demo, with a seed you choose in a window
```

`TRAINED MODEL.h5` is a Keras reference model used by the quick demo scripts. The from-scratch network lives in `CNN.py` and the layer files.

## Files

| File | Purpose |
|---|---|
| `CNN.py` | Loads data, defines the network, trains and tests |
| `layer.py` | Base class every layer extends |
| `convolution.py`, `correlate.py` | Convolution layer and the 2D correlation it uses |
| `dense.py`, `reshape.py`, `sigmoid.py` | Other layers |
| `losses.py` | Mean squared error and its derivative |
| `network.py` | Runs layers forward and trains with backpropagation |
| `test.py`, `gui.py` | Evaluation and GUI |
| `MNISTdata.hdf5` | MNIST data |
| `TRAINED MODEL.h5` | Keras reference model for the demo scripts |
