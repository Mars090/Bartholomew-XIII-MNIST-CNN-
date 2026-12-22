"""
Tkinter demo: enter a seed to see the from-scratch network's predictions
on 20 random MNIST test images. Needs weights.npz from CNN.py.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, Label, Entry, Button, messagebox, Frame
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from model import DATA_PATH, WEIGHTS_PATH, load_trained_network, load_test_images, predict_digits

if not os.path.exists(WEIGHTS_PATH):
    raise SystemExit(f"No weights found at '{WEIGHTS_PATH}'. Run 'python CNN.py' first to train and save them.")

network = load_trained_network(WEIGHTS_PATH)
x_test, y_test = load_test_images(DATA_PATH)
print("Model loaded successfully!")

canvas = None


def display_images():
    global canvas
    try:
        seed = int(seed_entry.get())
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(y_test), size=20, replace=False)
        predictions = predict_digits(network, x_test[indices])

        fig = plt.Figure(figsize=(8, 6))
        for i, idx in enumerate(indices):
            ax = fig.add_subplot(4, 5, i + 1)
            ax.imshow(x_test[idx, 0], cmap='gray')
            ax.set_title(f"T:{y_test[idx]}\nP:{predictions[i]}", fontsize=8)
            ax.axis('off')
        fig.tight_layout()

        if canvas is not None:
            canvas.get_tk_widget().destroy()
        canvas = FigureCanvasTkAgg(fig, master=display_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
    except ValueError:
        messagebox.showerror("Invalid Input", "Please enter a valid integer seed.")
    except Exception as e:
        messagebox.showerror("Error", str(e))


root = Tk()
root.title("Bartholomew XIII")

control_frame = Frame(root)
control_frame.pack(pady=10)
Label(control_frame, text="Enter Seed:").grid(row=0, column=0, padx=10, pady=10)
seed_entry = Entry(control_frame)
seed_entry.grid(row=0, column=1, padx=10, pady=10)
Button(control_frame, text="Load Images", command=display_images).grid(
    row=1, column=0, columnspan=2, pady=10
)

display_frame = Frame(root)
display_frame.pack(fill="both", expand=True, padx=10, pady=10)

root.mainloop()
