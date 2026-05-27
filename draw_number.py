import tkinter as tk

width, height = 28, 28
grid = [[0 for _ in range(width)] for _ in range(height)]


class DrawBoard:
    def __init__(self, root):
        self.root = root
        self.root.title("Neural Network Digit Predictor")

        self.grid = [[0 for _ in range(width)] for _ in range(height)]
        self.scale = 15
        
        # --- UI LAYOUT STRUCTURE ---
        # Main frame to hold the canvas and the sidebar side-by-side
        self.main_frame = tk.Frame(root, bg="#222")
        self.main_frame.pack(padx=10, pady=10)

        # 1. Left Side: The Drawing Canvas
        self.canvas = tk.Canvas(self.main_frame, width=width*self.scale, height=height*self.scale, bg="black", highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=10)
        self.canvas.bind('<B1-Motion>', self.draw) 

        # 2. Right Side: The AI Output Panel
        self.sidebar = tk.Frame(self.main_frame, bg="#222")
        self.sidebar.grid(row=0, column=1, padx=20, sticky="n")
        
        tk.Label(self.sidebar, text="Network Outputs", font=("Arial", 14, "bold"), fg="white", bg="#222").pack(pady=(0, 15))

        # Arrays to hold our UI elements so we can update them later
        self.digit_labels = []
        self.confidence_bars = []
        
        # Create a row for each digit (0 to 9)
        for digit in range(10):
            row_frame = tk.Frame(self.sidebar, bg="#222")
            row_frame.pack(anchor="w", pady=3)
            
            # Text label for the digit
            lbl = tk.Label(row_frame, text=f"{digit}: ", font=("Courier", 12, "bold"), fg="#aaa", bg="#222")
            lbl.pack(side="left")
            self.digit_labels.append(lbl)
            
            # The "Box/Bar" that will light up. We use a mini Canvas for this.
            bar = tk.Canvas(row_frame, width=150, height=18, bg="#111", highlightthickness=1, highlightbackground="#444")
            bar.pack(side="left", padx=5)
            
            # Create an inner rectangle inside the mini canvas that we can resize/recolor
            # Right now it's initialized to width=0 (invisible/hidden)
            fill_rect = bar.create_rectangle(0, 0, 0, 18, fill="#00ffcc", outline="")
            
            # Store both the canvas object and its internal rectangle reference
            self.confidence_bars.append((bar, fill_rect))

        # 3. Bottom: Controls
        self.btn_clear = tk.Button(root, text="Clear Canvas", command=self.clear, font=("Arial", 10), bg="#444", fg="white", activebackground="#555", activeforeground="white")
        self.btn_clear.pack(pady=10)

    def clear(self):
        self.canvas.delete("all")
        self.grid = [[0 for _ in range(width)] for _ in range(height)]
        self.update_output_panel([0.0] * 10)

    def draw(self, event):
        grid_x = event.x // self.scale
        grid_y = event.y // self.scale
        
        if 0 <= grid_x < 28 and 0 <= grid_y < 28:
            self.grid[grid_y][grid_x] += 20
            
            x1 = grid_x * self.scale
            y1 = grid_y * self.scale
            x2 = x1 + self.scale
            y2 = y1 + self.scale
            
            whiteness = min(255, self.grid[grid_y][grid_x])
            color = f'#{whiteness:02x}{whiteness:02x}{whiteness:02x}'
            
            self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline=color)

    def update_output_panel(self, probabilities):
        for digit in range(10):
            prob = probabilities[digit]
            bar_canvas, fill_rect = self.confidence_bars[digit]
            
            new_width = int(prob * 150)
            bar_canvas.coords(fill_rect, 0, 0, new_width, 18)
            
            red_val = int(100 * (1 - prob))
            green_val = int(100 * prob)
            blue_val = int(0)
            if prob > 0.1:
                color = f'#{red_val:02x}{green_val:02x}{blue_val:02x}'
                self.digit_labels[digit].config(fg="white")
            else:
                color = "#333333" # Dim gray if low probability
                self.digit_labels[digit].config(fg="#555")
                
            bar_canvas.itemconfig(fill_rect, fill=color)



if __name__ == "__main__":
    window = tk.Tk()
    window.configure(bg="#222")
    app = DrawBoard(window)
    window.mainloop()