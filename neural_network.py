import json
from layer import Layer


class NeuralNetwork:
    def __init__(self, layer_sizes,types):
        self.allinputs=[]
        self.layer_sizes = layer_sizes
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Layer(layer_sizes[i], layer_sizes[i+1],types[i]))

    def calculateOutputs (self, inputs):
        self.allinputs =[inputs]
        for layer in self.layers:
            inputs = layer.forward(inputs)
            self.allinputs.append(inputs)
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
        
    def get_all_gradients(self, predicted_outputs,target_outputs):
        all_layer_gradients_weights= []
        all_layer_gradients_biases= []


        all_layer_gradients_weights.append(self.layers[-1].get_output_gradiants(self.allinputs[-2], predicted_outputs, target_outputs)[0])
        all_layer_gradients_biases.append(self.layers[-1].get_output_gradiants(self.allinputs[-2], predicted_outputs, target_outputs)[1])

        layer_ahead = self.layers[-1]

        for i in reversed(range(len(self.layers)-1)):
            current_layer = self.layers[i]
            layer_delta_weights, layer_delta_biases = current_layer.get_error_gradiant(
                inputs=self.allinputs[i], 
                current_activations=self.allinputs[i + 1], 
                next_layer_weights=layer_ahead.weights, 
                next_layer_deltas=all_layer_gradients_biases[-1]
            )
           
            all_layer_gradients_weights.append(layer_delta_weights)
            all_layer_gradients_biases.append(layer_delta_biases)

            layer_ahead = current_layer

        all_layer_gradients_weights.reverse()
        all_layer_gradients_biases.reverse()
        return all_layer_gradients_weights, all_layer_gradients_biases
    

    def backpropagate(self, predicted_outputs, target_outputs, learning_rate,batch_size):
        dW, dB = self.get_all_gradients(predicted_outputs, target_outputs)
        
        if not hasattr(self, 'batch_weights'):
            self.batch_weights = []
            self.batch_biases = []
            
        self.batch_weights.append(dW)
        self.batch_biases.append(dB)
        
        if len(self.batch_weights) == batch_size:
            for i in range(len(self.layers)):
                avg_w = [
                    [
                        sum(self.batch_weights[j][i][r][c] for j in range(batch_size)) / batch_size
                        for c in range(len(self.batch_weights[0][i][0]))
                    ]
                    for r in range(len(self.batch_weights[0][i]))
                ]

                avg_b = [
                    sum(self.batch_biases[j][i][b] for j in range(batch_size)) / batch_size
                    for b in range(len(self.batch_biases[0][i]))
                ]
                
                self.layers[i].update_weights(avg_w, learning_rate)
                self.layers[i].update_biases(avg_b, learning_rate)
                
            self.batch_weights = []
            self.batch_biases = []