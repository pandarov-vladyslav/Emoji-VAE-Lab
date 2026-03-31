import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import os

from draw_window import open_draw_window
from generate_window import open_generate_window


def run_training():
    train_file = "train_vae.py"

    if not os.path.exists(train_file):
        messagebox.showerror("Error", f"File not found: {train_file}")
        return

    try:
        subprocess.Popen([sys.executable, train_file])
        messagebox.showinfo(
            "Training started",
            "Training script was launched in a separate process.\n"
            "Wait until it finishes, then open Generator Window."
        )
    except Exception as e:
        messagebox.showerror("Error", f"Could not start training:\n{e}")


def main():
    root = tk.Tk()
    root.title("Emoji VAE")
    root.geometry("420x320")
    root.resizable(False, False)

    title = tk.Label(
        root,
        text="Emoji Generator Project",
        font=("Arial", 18, "bold")
    )
    title.pack(pady=20)

    subtitle = tk.Label(
        root,
        text="Choose an action",
        font=("Arial", 12)
    )
    subtitle.pack(pady=5)

    btn_draw = tk.Button(
        root,
        text="Open Drawing Window",
        font=("Arial", 12),
        width=24,
        height=1,
        command=open_draw_window
    )
    btn_draw.pack(pady=8)

    btn_train = tk.Button(
        root,
        text="Train Model",
        font=("Arial", 12),
        width=24,
        height=1,
        command=run_training
    )
    btn_train.pack(pady=8)

    btn_generate = tk.Button(
        root,
        text="Open Generator Window",
        font=("Arial", 12),
        width=24,
        height=1,
        command=open_generate_window
    )
    btn_generate.pack(pady=8)

    root.mainloop()


if __name__ == "__main__":
    main()