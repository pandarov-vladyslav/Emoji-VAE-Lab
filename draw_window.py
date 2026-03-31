import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw

CANVAS_SIZE = 256
IMAGE_SIZE = 64
BRUSH_SIZE = 10
SAVE_FOLDER = "data/raw"


class DrawWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Draw Emoji Dataset")
        self.root.geometry("360x420")
        self.root.resizable(False, False)

        os.makedirs(SAVE_FOLDER, exist_ok=True)

        self.canvas = tk.Canvas(
            root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="white",
            cursor="cross"
        )
        self.canvas.pack(pady=10)

        self.canvas.bind("<B1-Motion>", self.paint)

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), "white")
        self.draw = ImageDraw.Draw(self.image)

        button_frame = tk.Frame(root)
        button_frame.pack(pady=10)

        clear_btn = tk.Button(
            button_frame,
            text="Clear",
            width=10,
            command=self.clear_canvas
        )
        clear_btn.grid(row=0, column=0, padx=5)

        save_btn = tk.Button(
            button_frame,
            text="Save",
            width=10,
            command=self.save_image
        )
        save_btn.grid(row=0, column=1, padx=5)

        exit_btn = tk.Button(
            button_frame,
            text="Exit",
            width=10,
            command=root.destroy
        )
        exit_btn.grid(row=0, column=2, padx=5)

        info = tk.Label(
            root,
            text="Draw emoji with mouse and save it to dataset",
            font=("Arial", 10)
        )
        info.pack(pady=5)

    def paint(self, event):
        x1 = event.x - BRUSH_SIZE
        y1 = event.y - BRUSH_SIZE
        x2 = event.x + BRUSH_SIZE
        y2 = event.y + BRUSH_SIZE

        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        self.draw.ellipse([x1, y1, x2, y2], fill="black")

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), "white")
        self.draw = ImageDraw.Draw(self.image)

    def save_image(self):
        files = [f for f in os.listdir(SAVE_FOLDER) if f.endswith(".png")]
        index = len(files) + 1
        filename = os.path.join(SAVE_FOLDER, f"emoji_{index:03d}.png")

        resized = self.image.resize((IMAGE_SIZE, IMAGE_SIZE))
        resized.save(filename)

        messagebox.showinfo("Saved", f"Image saved:\n{filename}")
        self.clear_canvas()


def open_draw_window():
    window = tk.Toplevel()
    DrawWindow(window)