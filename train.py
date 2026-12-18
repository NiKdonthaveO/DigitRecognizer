import os
import time
import random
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


def augment_image(flat_image):
    zoom = random.uniform(0.8, 1.15)
    shift_x = random.randint(-3, 3)
    shift_y = random.randint(-3, 3)
    brightness = random.uniform(0.85, 1.15)

    center = 13.5
    new_image = [0.0] * 784

    for y in range(28):
        for x in range(28):
            if not (0 <= x - shift_x < 28 and 0 <= y - shift_y < 28):
                continue

            src_x = center + (x - shift_x - center) / zoom
            src_y = center + (y - shift_y - center) / zoom
            if not (0.0 <= src_x <= 27.0 and 0.0 <= src_y <= 27.0):
                continue

            x0 = int(src_x // 1)
            y0 = int(src_y // 1)
            fx = src_x - x0
            fy = src_y - y0
            value = 0.0
            for yy, wy in ((y0, 1.0 - fy), (y0 + 1, fy)):
                for xx, wx in ((x0, 1.0 - fx), (x0 + 1, fx)):
                    if 0 <= xx < 28 and 0 <= yy < 28:
                        value += flat_image[yy * 28 + xx] * wx * wy

            new_image[y * 28 + x] = min(1.0, value * brightness)

    return new_image



if __name__== "__main__":
    def epoch(inputs, expected_outputs, learning_rate, random_offset=0.0):
        order = list(range(len(inputs)))
        random.shuffle(order)

        predicted_rigth = []
        batch_predicted_rigth = []
        batch_loss = []
        loss = []

        for step, i in enumerate(order):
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

            neuralnetwork.backpropagate(predicted_outputs, target_outputs, learning_rate=learning_rate, batch_size=batch_size)

            if (step+1) % print_every == 0:
                print(f"After {step+1} samples:")
                print(f"Batch Accuracy: {sum(batch_predicted_rigth) / len(batch_predicted_rigth) * 100:.4f}%")
                print(f"Batch Cost = {sum(batch_loss) / len(batch_loss):.4f}")
                batch_predicted_rigth.clear()
                batch_loss.clear()

        return sum(predicted_rigth) / len(predicted_rigth), sum(loss) / len(loss)


    neuralnetwork = NeuralNetwork([784, 128, 64, 10],["RELU", "RELU", "SOFTMAX"])
    start_from = None          
    write_to_file = "trained_network_new.json"
    train_on = ["mnist_train.csv","emnist_normalized_train.csv"]
    learning_rate = 0.1
    lr_decay_per_epoch = 0.85    
    num_epoch = 5  
    random_offset = 0.5        
    batch_size = 64
    print_every = 6400

    if start_from:
        neuralnetwork.load(start_from)

    inputs, expected_outputs = [], []
    for data_file in train_on:
        if not os.path.exists(data_file):
            print(f"Skipping {data_file} (file not found)")
            continue
        imgs, labels = load_mnist_csv(data_file)
        inputs.extend(imgs)
        expected_outputs.extend(labels)
    if not inputs:
        print("No training data found.")
        exit()


    print("Starting training...")
    start_time = time.time()

    for i in range(num_epoch):
        lr = learning_rate * (lr_decay_per_epoch ** i)
        accuracy, cost = epoch(inputs, expected_outputs, lr, random_offset)
        print(f"Epoch #{i + 1} completed (learning rate {lr:.5f}):")
        print(f"Prediction:{accuracy*100:.4f}%")
        print(f"Cost = {cost:.4f}")
        neuralnetwork.save(write_to_file)   

    end_time = time.time()

    print(f"Training completed in {end_time - start_time:.2f} seconds.")

    neuralnetwork.save(write_to_file)
