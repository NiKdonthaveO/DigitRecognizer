"""
A pen that draws the way the MNIST training digits look.

MNIST digits are 28x28 pictures where the strokes are about 2-3 pixels thick
with soft grey edges. This pen draws exactly that, straight into a 28x28 grid,
so the drawing board IS the network's input: what you see is what it gets.

How the soft edges work: behind the scenes every pixel is split into 4x4 tiny
sub-pixels. The pen covers sub-pixels, and each pixel's value is simply the
fraction of its 16 sub-pixels that are covered (0.0 = black ... 1.0 = white).

Pure Python, no dependencies.
"""

SIZE = 28          # the grid is SIZE x SIZE pixels, same as MNIST
PEN = 2.6          # pen thickness in grid pixels (MNIST strokes are ~2-3 px)
SUPERSAMPLE = 4    # each pixel is split into 4x4 sub-pixels for the soft edges


class MnistPen:
    def __init__(self, size=SIZE, pen=PEN, ss=SUPERSAMPLE):
        self.size = size
        self.pen = pen
        self.ss = ss
        self.n = size * ss
        self.clear()

    def clear(self):
        self.hi = bytearray(self.n * self.n)          # sub-pixels: 1 = covered by the pen
        self.pixels = [0.0] * (self.size * self.size)  # the 28x28 picture, row by row (like the CSV)

    def line(self, x0, y0, x1, y1):
        """
        Draw a round-ended line between two points given in grid units
        (0..28, so pixel (3, 5) covers x 3..4 and y 5..6).
        Returns the indices of the pixels whose value changed.
        """
        ss, n = self.ss, self.n
        ax, ay, bx, by = x0 * ss, y0 * ss, x1 * ss, y1 * ss
        r = self.pen / 2.0 * ss
        r2 = r * r
        dx, dy = bx - ax, by - ay
        seg_len2 = dx * dx + dy * dy

        x_lo = max(0, int(min(ax, bx) - r))
        x_hi = min(n - 1, int(max(ax, bx) + r) + 1)
        y_lo = max(0, int(min(ay, by) - r))
        y_hi = min(n - 1, int(max(ay, by) + r) + 1)
        if x_lo > x_hi or y_lo > y_hi:
            return []          # the line is completely outside the board

        hi = self.hi
        for sy in range(y_lo, y_hi + 1):
            py = sy + 0.5
            row = sy * n
            for sx in range(x_lo, x_hi + 1):
                if hi[row + sx]:
                    continue
                px = sx + 0.5
                # distance from this sub-pixel to the line
                if seg_len2 == 0:
                    t = 0.0
                else:
                    t = ((px - ax) * dx + (py - ay) * dy) / seg_len2
                    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                qx = ax + t * dx - px
                qy = ay + t * dy - py
                if qx * qx + qy * qy <= r2:
                    hi[row + sx] = 1

        # Recalculate only the pixels the line could have touched.
        changed = []
        inv = 1.0 / (ss * ss)
        for gy in range(y_lo // ss, y_hi // ss + 1):
            for gx in range(x_lo // ss, x_hi // ss + 1):
                covered = 0
                for yy in range(gy * ss, gy * ss + ss):
                    start = yy * n + gx * ss
                    covered += sum(hi[start:start + ss])
                value = covered * inv
                i = gy * self.size + gx
                if value != self.pixels[i]:
                    self.pixels[i] = value
                    changed.append(i)
        return changed
