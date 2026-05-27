import json
from layer import Layer


class NeuralNetwork:
    def __init__(self, layers_sizes):
        self.layers = []
        for i in range(len(layers_sizes) - 1):
            self.layers.append(Layer(layers_sizes[i], layers_sizes[i+1], "RELU"))
        self.layers[-1].type = "SIGMOID" 

    def calculateOutputs (self, inputs):
        for layer in self.layers:
            inputs = layer.forward(inputs)
        return inputs
    
    def save(self, filename):
        network_data = {
            "weights": [layer.weights for layer in self.layers],
            "biases": [layer.biases for layer in self.layers]
        }
        with open(filename, "w") as f:
            json.dump(network_data, f, indent=4)
        print(f"Network saved to {filename}")

    def load(self, filename):
        with open(filename, "r") as f:
            network_data = json.load(f)
        for i, layer in enumerate(self.layers):
            layer.weights = network_data["weights"][i]
            layer.biases = network_data["biases"][i]
        print(f"Network loaded from {filename}")
