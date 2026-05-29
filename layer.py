import random
import math

class Layer:
    def __init__(self, input_size, output_size, type):
        self.input_size = input_size
        self.output_size = output_size
        self.type = type.upper().strip()

        std = math.sqrt(2.0 / input_size)
        xavier = math.sqrt(6.0 / (input_size + output_size))

        if self.type == "RELU":
            self.weights = [[random.uniform(-std, std) for _ in range(input_size)] for _ in range(output_size)]
            self.biases = [0.01 for _ in range(output_size)]
        elif self.type == "SIGMOID" or self.type == "SOFTMAX":
            self.weights = [[random.uniform(-xavier, xavier) for _ in range(input_size)] for _ in range(output_size)]
            self.biases = [0.0 for _ in range(output_size)]


    def forward(self, inputs, straight_outputs=False):
        outputs = []
        for i in range(self.output_size):
            neuron_sum = self.biases[i]
            for j in range (self.input_size):
                neuron_sum += inputs[j] * self.weights[i][j]
            outputs.append(neuron_sum)

        if straight_outputs==False:
            if(self.type == "SIGMOID"):
                outputs = self.SIGMOID(outputs)

            elif(self.type == "RELU"):
                outputs = self.RELU(outputs)
            elif(self.type == "SOFTMAX"):
                outputs = self.SOFTMAX(outputs)


        return outputs
    

    def RELU(self, inputs):
        return [max(0, x) for x in inputs]
     
    def SIGMOID(self, inputs):
        return [1 / (1 + math.exp(-max(-500, min(500, x)))) for x in inputs]
    
    def SOFTMAX(self, inputs):
        max_val = max(inputs)
        exponents = [math.exp(i - max_val) for i in inputs]
        sum_exponents = sum(exponents)
        probabilities = [e / sum_exponents for e in exponents]
        return probabilities
    
    def get_derivative_weights(self, inputs, predicted_outputs, target_outputs,getdeltas=False):
        dCda = [2 * (predicted_outputs[j] - target_outputs[j]) for j in range(len(predicted_outputs))]
        dadz = []
        for x in predicted_outputs:
            if self.type == "SIGMOID":
                dadz.append(x * (1.0 - x))
            elif self.type == "RELU":
                dadz.append(1.0 if x > 0 else 0.0)
            elif self.type == "SOFTMAX":
                dadz.append(1.0)
        dzdw= inputs
        dCdw =[]
        deltas = [dCda[j] * dadz[j] for j in range(len(predicted_outputs))]

        for j in range(len(predicted_outputs)):
            layer_neuron_gradiant = []

            for k in range(len(inputs)):
                weight_gradient = deltas[j] * dzdw[k]
                layer_neuron_gradiant.append(weight_gradient)

            dCdw.append(layer_neuron_gradiant)

        if getdeltas:
            return deltas
        else:
            return dCdw
    
    def get_derivative_biases(self, inputs, predicted_outputs, target_outputs):
        dCda = [2 * (predicted_outputs[j] - target_outputs[j]) for j in range(len(predicted_outputs))]
        dadz = []
        for x in predicted_outputs:
            if self.type == "SIGMOID":
                dadz.append(x * (1.0 - x))
            elif self.type == "RELU":
                dadz.append(1.0 if x > 0 else 0.0)
            elif self.type == "SOFTMAX":
                dadz.append(1.0)
        dzdb= 1
        dCdb =[]
        
        for j in range(len(predicted_outputs)):
            layer_neuron_gradiant = dCda[j] * dadz[j] * dzdb
            dCdb.append(layer_neuron_gradiant)

        return dCdb
    

    def update_weights(self, dCdw, learning_rate):
        for i in range(self.output_size):
            for j in range(self.input_size):
                self.weights[i][j] -= learning_rate * dCdw[i][j]

    def update_biases(self, dCdb, learning_rate):
        for i in range(self.output_size):
            self.biases[i] -= learning_rate * dCdb[i]

    def get_error_gradiant(self, inputs, current_activations, next_layer_weights, next_layer_deltas):
        hidden_weight_gradients = []
        hidden_bias_gradients = []
        
        for j in range(len(current_activations)):
            hidden_target = 0.0
            for out in range(len(next_layer_deltas)):
                hidden_target += next_layer_weights[out][j] * next_layer_deltas[out]
                
            if self.type == "SIGMOID":
                slope = current_activations[j] * (1.0 - current_activations[j])
            elif self.type == "RELU":
                slope = 1.0 if current_activations[j] > 0 else 0.0
            elif self.type == "SOFTMAX":
                slope = 1.0

            hidden_delta = hidden_target * slope
            
            hidden_bias_gradients.append(hidden_delta)
            
            neuron_weight_gradients = []
            for k in range(len(inputs)):
                neuron_weight_gradients.append(hidden_delta * inputs[k])
            hidden_weight_gradients.append(neuron_weight_gradients)
            
        return hidden_weight_gradients, hidden_bias_gradients
        