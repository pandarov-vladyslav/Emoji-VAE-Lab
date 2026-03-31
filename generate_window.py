import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import torch
import torch.nn as nn

MODEL_PATH = "models/vae.pth"
LATENT_DIM = 8
IMAGE_SIZE = 64


class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(IMAGE_SIZE * IMAGE_SIZE, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, IMAGE_SIZE * IMAGE_SIZE),
            nn.Sigmoid()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.decoder(z)
        return x.view(-1, 1, IMAGE_SIZE, IMAGE_SIZE)

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


class GenerateWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Generate Emoji")
        self.root.geometry("420x520")
        self.root.resizable(False, False)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = VAE().to(self.device)
        self.model_loaded = False

        self.image_label = tk.Label(root, text="No image yet")
        self.image_label.pack(pady=15)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)

        load_btn = tk.Button(
            btn_frame,
            text="Load Model",
            width=12,
            command=self.load_model
        )
        load_btn.grid(row=0, column=0, padx=5, pady=5)

        gen_btn = tk.Button(
            btn_frame,
            text="Generate",
            width=12,
            command=self.generate_image
        )
        gen_btn.grid(row=0, column=1, padx=5, pady=5)

        gen9_btn = tk.Button(
            btn_frame,
            text="Generate 9",
            width=12,
            command=self.generate_grid
        )
        gen9_btn.grid(row=0, column=2, padx=5, pady=5)

        save_btn = tk.Button(
            btn_frame,
            text="Save Image",
            width=12,
            command=self.save_generated_image
        )
        save_btn.grid(row=1, column=0, padx=5, pady=10)

        exit_btn = tk.Button(
            btn_frame,
            text="Exit",
            width=12,
            command=root.destroy
        )
        exit_btn.grid(row=1, column=1, padx=5, pady=10)

        self.status_label = tk.Label(
            root,
            text="Load trained VAE model first",
            font=("Arial", 10)
        )
        self.status_label.pack(pady=5)

        self.current_pil_image = None
        self.current_tk_image = None

    def load_model(self):
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror(
                "Model not found",
                f"File not found:\n{MODEL_PATH}\n\nFirst run training."
            )
            return

        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        self.model.eval()
        self.model_loaded = True
        self.status_label.config(text="Model loaded successfully")

    def generate_single_pil(self, scale=1.0): #0.5
        with torch.no_grad():
            z = torch.randn(1, LATENT_DIM).to(self.device) * scale
            generated = self.model.decode(z).cpu().squeeze().numpy()

        generated = (generated * 255).clip(0, 255).astype("uint8")
        pil_img = Image.fromarray(generated, mode="L")
        return pil_img

    def generate_image(self):
        if not self.model_loaded:
            messagebox.showwarning("Model not loaded", "Please load the model first.")
            return

        pil_img = self.generate_single_pil(scale=0.5).resize((256, 256))
        self.current_pil_image = pil_img

        self.current_tk_image = ImageTk.PhotoImage(pil_img)
        self.image_label.config(image=self.current_tk_image, text="")
        self.status_label.config(text="One emoji generated")

    def generate_grid(self):
        if not self.model_loaded:
            messagebox.showwarning("Model not loaded", "Please load the model first.")
            return

        cell_size = 96
        grid_size = 3
        margin = 4

        canvas_size = grid_size * cell_size + (grid_size - 1) * margin
        grid_image = Image.new("L", (canvas_size, canvas_size), "white")

        for row in range(grid_size):
            for col in range(grid_size):
                img = self.generate_single_pil(scale=0.5).resize((cell_size, cell_size))
                x = col * (cell_size + margin)
                y = row * (cell_size + margin)
                grid_image.paste(img, (x, y))

        self.current_pil_image = grid_image

        self.current_tk_image = ImageTk.PhotoImage(grid_image)
        self.image_label.config(image=self.current_tk_image, text="")
        self.status_label.config(text="Grid of 9 emojis generated")

    def save_generated_image(self):
        if self.current_pil_image is None:
            messagebox.showwarning("No image", "Generate an image first")
            return

        save_folder = "data/generated"
        os.makedirs(save_folder, exist_ok=True)

        files = [f for f in os.listdir(save_folder) if f.endswith(".png")]
        index = len(files) + 1
        filename = os.path.join(save_folder, f"generated_{index:03d}.png")

        self.current_pil_image.save(filename)
        messagebox.showinfo("Saved", f"Generated image saved:\n{filename}")


def open_generate_window():
    window = tk.Toplevel()
    GenerateWindow(window)