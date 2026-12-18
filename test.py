import os
import sys
import time
from neural_network import NeuralNetwork 
from train import load_mnist_csv, get_target

if __name__== "__main__":
    neuralnetwork = NeuralNetwork([784, 128, 64, 10],["RELU", "RELU", "SOFTMAX"])
    model_file = sys.argv[1] if len(sys.argv) > 1 else "trained_network.json"
    test_on = sys.argv[2] if len(sys.argv) > 2 else "mnist_test.csv"
    neuralnetwork.load(model_file)

    try:
        inputs, expected_outputs = load_mnist_csv(test_on)
    except FileNotFoundError as e:
        print(e)
        exit()

    print("Starting testing...")
    start_time = time.time()

    loss =[]
    predicted_rigth=[]

    for i in range(len(inputs)):
        target_outputs=get_target(expected_outputs[i])
        predicted_outputs=neuralnetwork.calculateOutputs(inputs[i])
        
        neuron_errors=[]
     
        for j in range(10):
            neuron_errors.append((target_outputs[j] - predicted_outputs[j])** 2)

        loss.append(sum(neuron_errors))
        cost = sum(loss) / len(loss)

        if(predicted_outputs.index(max(predicted_outputs)) == target_outputs.index(1.0)):
            predicted_rigth.append(1)
        else:
            predicted_rigth.append(0)

    end_time = time.time()
    print(f"Testing completed in {end_time - start_time:.2f} seconds.")
    print(f"Prediction: {sum(predicted_rigth)/len(predicted_rigth)*100:.4f}%")
    print(f"Cost = {cost:.4f}")
