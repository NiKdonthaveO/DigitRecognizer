Digit Recognizer
A custom neural network built from scratch in pure Python. No external ML frameworks like PyTorch or TensorFlow were used.
Has a working drawing board where you can test it.


How to use:
Train: Run python/pypy train.py to train the model on your dataset.

Test: Run python/pypy test.py to test the doel on your dataset

DrawBoard: Run python main.py to open the drawing board and test it in real-time.

The dataset needs to be .csv formated I got mine from:
https://git-disl.github.io/GTDLBench/datasets/mnist_datasets/


Notes:
I best train network is trained_network_mnist_old.json performing:
Prediction: 94.1300%
Cost = 0.0978

train.py, test.py, main.py are all connected to trained_network_mnist_old.json change / make new json files if you want diffrent once

drawing should be done in the center of the board for better results 

EMNIST network isnt compatable with MNIST networks or the drawing board
The neural_network has implemented RELU activation but it doesnt work in long term training


Requirements:
Python 3.x (or PyPy for ~10x training speed)


Dataset: Trained on MNIST and EMNIST.

