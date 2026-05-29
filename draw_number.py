import tkinter as tk

width, height = 28, 28
grid = [[0 for _ in range(width)] for _ in range(height)]


class DrawBoard:
    def __init__(self, root):
        self.root = root
        self.root.title("Neural Network Digit Predictor")

        self.grid = [[0 for _ in range(width)] for _ in range(height)]
        self.scale = 15
        
        self.main_frame = tk.Frame(root, bg="#222")
        self.main_frame.pack(padx=10, pady=10)

        self.canvas = tk.Canvas(self.main_frame, width=width*self.scale, height=height*self.scale, bg="black", highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=10)
        self.canvas.bind('<B1-Motion>', self.draw) 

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
        self.canvas.delete("all")
        self.grid = [[0 for _ in range(width)] for _ in range(height)]
        self.update_output_panel([0.0] * 10)

    def draw(self, event):
        grid_x = event.x // self.scale
        grid_y = event.y // self.scale
        
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                nx = grid_x + dx
                ny = grid_y + dy
                
                if 0 <= nx < width and 0 <= ny < height:
                    intensity = 60 if dx == 0 and dy == 0 else 20
                    
                    self.grid[ny][nx] = min(255, self.grid[ny][nx] + intensity)
                    
                    whiteness = self.grid[ny][nx]
                    color = f'#{whiteness:02x}{whiteness:02x}{whiteness:02x}'
                    
                    x1 = nx * self.scale
                    y1 = ny * self.scale
                    x2 = x1 + self.scale
                    y2 = y1 + self.scale
                    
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