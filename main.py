import sys
import tkinter as tk

from neural_network import NeuralNetwork
from draw_number import DrawBoard
from draw_number import grid, width, height

MODEL_FILE = sys.argv[1] if len(sys.argv) > 1 else "trained_network.json"

inputsize = width * height

neuralnetwork = NeuralNetwork([inputsize, 128, 64, 10],["RELU", "RELU", "SOFTMAX"])
neuralnetwork.load(MODEL_FILE)
print(f"Using {MODEL_FILE}")


window = tk.Tk()
window.configure(bg="#222")

app = DrawBoard(window)

def live_prediction(event):
    flat_inputs = app.get_network_input()

    outputs = neuralnetwork.calculateOutputs(flat_inputs)

    app.update_output_panel(outputs)

app.canvas.bind('<ButtonRelease-1>', live_prediction)
window.mainloop()
