import os
import time
from neural_network import NeuralNetwork 

def load_mnist_csv(filename):
    images = []
    labels = []

    print(f"Loading data from {filename}...")
    with open(filename, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            labels.append(int(parts[0]))
            images.append([int(x) / 255.0 for x in parts[1:]])

    print(f"Loaded {len(images)} images and labels.")
    return images, labels

def get_target (label):
    target = [0.0] * 10
    target[label] = 1.0
    return target

import random

def augment_image(flat_image):
    #doesnt work
    shift_x = random.randint(-2, 2)
    shift_y = random.randint(-2, 2)
    
    brightness = random.uniform(0.85, 1.15)
    
    new_image = [0.0] * 784
    
    for i in range(784):
        x = i % 28
        y = i // 28
        
        new_x = x + shift_x
        new_y = y + shift_y
        
        if 0 <= new_x < 28 and 0 <= new_y < 28:
            new_idx = new_y * 28 + new_x
            new_image[new_idx] = max(255.0, flat_image[i] * brightness)
            
    return new_image



if __name__== "__main__":
    def epoch(data_file, learning_rate, learning_rate_decay, random_offset=0.0):
        try:
            inputs, expected_outputs = load_mnist_csv(data_file[0])
            inputs2, expected_outputs2 = load_mnist_csv(data_file[1])
            inputs.extend(inputs2)
            expected_outputs.extend(expected_outputs2)
        except FileNotFoundError as e:
            print(e)
            exit()

        for i in range(len(inputs)):
            target_outputs=get_target(expected_outputs[i])
            if random.random() < random_offset:
                messy_input = augment_image(inputs[i])
                predicted_outputs = neuralnetwork.calculateOutputs(messy_input)
            else:
                predicted_outputs = neuralnetwork.calculateOutputs(inputs[i])
            neuron_errors=[]
        
            for j in range(10):
                neuron_errors.append((target_outputs[j] - predicted_outputs[j])** 2)

            batch_loss.append(sum(neuron_errors))
            loss.append(sum(neuron_errors))
            

            if(predicted_outputs.index(max(predicted_outputs)) == target_outputs.index(1.0)):
                predicted_rigth.append(1)
                batch_predicted_rigth.append(1)
            else:
                predicted_rigth.append(0)
                batch_predicted_rigth.append(0)



            # print(f"Sample #{i+1}: AI guessed [{predicted_outputs.index(max(predicted_outputs))}] - Actual Digit is [{target_outputs.index(1.0)}]")
            # print(f"Sample #{i+1}: Loss = {loss[-1]:.4f}")


            learning_rate = learning_rate * (1.0 / (1.0 + learning_rate_decay * (i + 1)))

            neuralnetwork.backpropagate(predicted_outputs, target_outputs, learning_rate=learning_rate, batch_size=batch_size)

            if ( i+1) % batch_size == 0:
                print(f"After {i+1} samples:")
                print(f"Batch Accuracy: {sum(batch_predicted_rigth) / len(batch_predicted_rigth) * 100:.4f}%")
                print(f"Batch Cost = {sum(batch_loss) / len(batch_loss):.4f}")
                batch_predicted_rigth.clear()
                batch_loss.clear()
    

    neuralnetwork = NeuralNetwork([784, 128, 64, 10],["RELU", "RELU", "SOFTMAX"])
    neuralnetwork.load("trained_network_mnist_RELU.json")
    write_to_file = "trained_network_mnist_RELU.json"
    train_on = ["mnist_train.csv","emnist_normalized_train.csv"]
    learning_rate=0.01
    learning_rate_decay = 0.000001
    num_epoch = 20
    random_offset=0.0
    batch_size = 64
  


    print("Starting training...")
    start_time = time.time()


    loss =[]
    predicted_rigth=[]
    batch_predicted_rigth = []
    batch_loss = []
    
    for i in range(num_epoch):
        epoch(train_on,learning_rate/(i + 1), learning_rate_decay,random_offset)
        cost = sum(loss) / len(loss)
        print(f"Epoch #{i + 1} completed:")
        print(f"Prediction:{sum(predicted_rigth)/len(predicted_rigth)*100:.4f}%")
        print(f"Cost = {cost:.4f}")

    end_time = time.time()

    print(f"Training completed in {end_time - start_time:.2f} seconds.")
   
    neuralnetwork.save(write_to_file)

    