import random
import math

class Layer:
    def __init__(self, input_size, output_size, type):
        self.input_size = input_size
        self.output_size = output_size
        self.type = type.upper()
        self.weights = [[random.uniform(-1, 1) for _ in range(input_size)] for _ in range(output_size)]
        self.biases = [random.uniform(-1, 1) for _ in range(output_size)]


    def forward(self, inputs):
        outputs = []
        for i in range(self.output_size):
            neuron_sum = self.biases[i]
            for j in range (self.input_size):
                neuron_sum += inputs[j] * self.weights[i][j]
            outputs.append(neuron_sum)

        if(self.type == "SIGMOID"):
            outputs = self.SIGMOID(outputs)

        elif(self.type == "RELU"):
            outputs = self.RELU(outputs)


        return outputs
    

    def RELU(self, inputs):
        return [max(0, x) for x in inputs]
     
    def SIGMOID(self, inputs):
        return [1/ (1+ math.exp(-x)) for x in inputs]