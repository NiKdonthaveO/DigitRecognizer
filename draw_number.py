import tkinter as tk

from mnist_pen import MnistPen

width, height = 28, 28
grid = [[0 for _ in range(width)] for _ in range(height)]


class DrawBoard:
    """
    One picture: the board is the network's input.

    You draw straight into the 28x28 grid (shown 15x bigger) with a pen that
    makes strokes like the MNIST training digits.
    """

    def __init__(self, root):
        self.root = root
        self.root.title("Neural Network Digit Predictor")

        self.scale = 15
        self.pen = MnistPen(size=width)
        self.last_point = None
        self.grid = [[0 for _ in range(width)] for _ in range(height)]

        self.main_frame = tk.Frame(root, bg="#222")
        self.main_frame.pack(padx=10, pady=10)

        self.canvas = tk.Canvas(self.main_frame, width=width*self.scale, height=height*self.scale, bg="black", highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=10)
        self.canvas.bind('<ButtonPress-1>', self.start_stroke)
        self.canvas.bind('<B1-Motion>', self.draw)

        # One square per grid pixel. Their brightness is exactly what the network gets.
        s = self.scale
        self.pixel_squares = [
            self.canvas.create_rectangle(x*s, y*s, x*s + s, y*s + s, fill="black", outline="")
            for y in range(height) for x in range(width)
        ]

        self.sidebar = tk.Frame(self.main_frame, bg="#222")
        self.sidebar.grid(row=0, column=1, padx=20, sticky="n")

        tk.Label(self.sidebar, text="Network Outputs", font=("Arial", 14, "bold"), fg="white", bg="#222").pack(pady=(0, 15))

        self.digit_labels = []
        self.confidence_bars = []

        for digit in range(10):
            row_frame = tk.Frame(self.sidebar, bg="#222")
            row_frame.pack(anchor="w", pady=3)

            lbl = tk.Label(row_frame, text=f"{digit}: ", font=("Courier", 12, "bold"), fg="#aaa", bg="#222")
            lbl.pack(side="left")
            self.digit_labels.append(lbl)

            bar = tk.Canvas(row_frame, width=150, height=18, bg="#111", highlightthickness=1, highlightbackground="#444")
            bar.pack(side="left", padx=5)

            fill_rect = bar.create_rectangle(0, 0, 0, 18, fill="#00ffcc", outline="")

            self.confidence_bars.append((bar, fill_rect))

        self.btn_clear = tk.Button(root, text="Clear Canvas", command=self.clear, font=("Arial", 10), bg="#444", fg="white", activebackground="#555", activeforeground="white")
        self.btn_clear.pack(pady=10)

    def clear(self):
        self.pen.clear()
        for square in self.pixel_squares:
            self.canvas.itemconfig(square, fill="black")
        self.last_point = None
        self.grid = [[0 for _ in range(width)] for _ in range(height)]
        self.update_output_panel([0.0] * 10)

    def to_grid(self, event):
        # canvas pixels -> grid units (0..28)
        return event.x / self.scale, event.y / self.scale

    def start_stroke(self, event):
        x, y = self.to_grid(event)
        self.last_point = (x, y)
        self.paint(self.pen.line(x, y, x, y))      # a single click makes a dot

    def draw(self, event):
        x, y = self.to_grid(event)
        if self.last_point is None:
            self.start_stroke(event)
            return
        x0, y0 = self.last_point
        self.last_point = (x, y)
        # Draw a line from the previous mouse position, so fast movement leaves no gaps.
        self.paint(self.pen.line(x0, y0, x, y))

    def paint(self, changed_pixels):
        for i in changed_pixels:
            v = int(round(self.pen.pixels[i] * 255))
            self.canvas.itemconfig(self.pixel_squares[i], fill=f'#{v:02x}{v:02x}{v:02x}')

    def get_network_input(self):
        """The 784 pixel values in [0, 1], row by row - exactly what is on the board."""
        flat = list(self.pen.pixels)
        self.grid = [[int(round(flat[y * width + x] * 255)) for x in range(width)] for y in range(height)]
        return flat

    def update_output_panel(self, probabilities):
        for digit in range(10):
            prob = probabilities[digit]
            bar_canvas, fill_rect = self.confidence_bars[digit]

            new_width = int(prob * 150)
            bar_canvas.coords(fill_rect, 0, 0, new_width, 18)

            red_val = int(100 * (1 - prob))
            green_val = int(100 * prob)
            blue_val = int(0)
            if prob > 0.001:
                color = f'#{red_val:02x}{green_val:02x}{blue_val:02x}'
                self.digit_labels[digit].config(fg="white")
            else:
                color = "#333333"
                self.digit_labels[digit].config(fg="#555")

            bar_canvas.itemconfig(fill_rect, fill=color)



if __name__ == "__main__":
    window = tk.Tk()
    window.configure(bg="#222")
    app = DrawBoard(window)
    window.mainloop()
