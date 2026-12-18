# Digit Recognizer

A neural network built from scratch in pure Python. No ML libraries like PyTorch or TensorFlow, no NumPy.
It comes with a drawing board where you draw a digit and the network guesses it live.

## Results

The main network is `trained_network.json`:

- Layers: 784 -> 128 -> 64 -> 10 (ReLU, ReLU, Softmax)
- Trained for 5 epochs on MNIST + EMNIST with `train.py`
- 98.63% on the MNIST test set (10,000 digits)
- 98.97% on the EMNIST test set (40,000 digits)

## How to use

Drawing board (opens a window, draw a digit with the mouse):

    python main.py

Test the network:

    python test.py
    python test.py trained_network.json emnist_normalized_test.csv

Train a new network (saves to `trained_network_new.json` after every epoch, so it never overwrites the main one):

    pypy3.11\pypy.exe train.py

PyPy runs the same code about 4x faster than normal Python, so it is used for training.
`main.py` and `test.py` use `trained_network.json` by default; give another file name to try a different network, e.g. `python main.py trained_network_new.json`.

## How it works

- `layer.py`, `neural_network.py` - the network: forward pass, backpropagation, mini-batch gradient descent
- `train.py` - training loop. Shuffles the data every epoch, and half of the images get a random copy that is
  moved up to 3 pixels and made 80-115% bigger/smaller, so the network recognizes digits wherever and however big you draw them
- `test.py` - accuracy on a test set
- `draw_number.py`, `main.py` - the drawing board. You draw straight into the 28x28 grid the network reads
- `mnist_pen.py` - the pen: draws strokes like the MNIST digits (about 2.6 pixels thick with soft grey edges)
- `normalize_emnist.py` - EMNIST images are stored flipped; this fixes them so they look like MNIST

## Datasets

The data files are not in the repo, download them as .csv files and put them in this folder.

- MNIST: `mnist_train.csv`, `mnist_test.csv` from https://git-disl.github.io/GTDLBench/datasets/mnist_datasets/
- EMNIST digits: `emnist-digits-train.csv`, `emnist-digits-test.csv`. Run `normalize_emnist.py` on each
  (set `INPUT_CSV` / `OUTPUT_CSV` at the top) to get `emnist_normalized_train.csv` and `emnist_normalized_test.csv`

## Requirements

Python 3 (tkinter is included with the normal Windows installer). PyPy is optional, for faster training.
