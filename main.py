import tkinter as tk

from neural_network import NeuralNetwork 
from draw_number import DrawBoard
from draw_number import grid, width, height

inputsize = width * height

neuralnetwork = NeuralNetwork([inputsize, 128, 64, 10],["SIGMOID", "SIGMOID", "SOFTMAX"])
neuralnetwork.load("trained_network_mnist_old.json")


window = tk.Tk()
window.configure(bg="#222")

app = DrawBoard(window)

def live_prediction(event):
    app.draw(event)

    flat_inputs = []
    for row in app.grid:
        for pixel in row:
            flat_inputs.append(pixel / 255.0)
            
    outputs = neuralnetwork.calculateOutputs(flat_inputs)
    
    app.update_output_panel(outputs)

app.canvas.bind('<ButtonRelease-1>', live_prediction)
window.mainloop()