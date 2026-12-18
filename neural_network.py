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


        out_dW, out_dB = self.layers[-1].get_output_gradiants(self.allinputs[-2], predicted_outputs, target_outputs)
        all_layer_gradients_weights.append(out_dW)
        all_layer_gradients_biases.append(out_dB)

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

        if getattr(self, 'batch_count', 0) == 0:
            self.sum_weights = [[row[:] for row in layer_dW] for layer_dW in dW]
            self.sum_biases = [layer_dB[:] for layer_dB in dB]
            self.batch_count = 1
        else:
            for i in range(len(self.layers)):
                sw, gw = self.sum_weights[i], dW[i]
                for r in range(len(sw)):
                    sw_r, gw_r = sw[r], gw[r]
                    for c in range(len(sw_r)):
                        sw_r[c] += gw_r[c]
                sb, gb = self.sum_biases[i], dB[i]
                for b in range(len(sb)):
                    sb[b] += gb[b]
            self.batch_count += 1

        if self.batch_count == batch_size:
            for i in range(len(self.layers)):
                avg_w = [[v / batch_size for v in row] for row in self.sum_weights[i]]
                avg_b = [v / batch_size for v in self.sum_biases[i]]

                self.layers[i].update_weights(avg_w, learning_rate)
                self.layers[i].update_biases(avg_b, learning_rate)

            self.batch_count = 0
