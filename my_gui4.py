import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import time

# ייבוא הפונקציות מהקובץ החדש
from my_warp4 import warp_vectorized_nn, warp_vectorized_bilinear

class ImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Vectorized Warp Demo - Ex 4")
        self.root.geometry("600x600")

        self.original_image = None
        self.current_image = None
        self.display_scale = 1.0

        self.build_gui()

    def build_gui(self):
        top_frame = tk.Frame(self.root)
        top_frame.pack(side=tk.TOP, fill=tk.X)

        tk.Button(top_frame, text="Load Image", command=self.load_image).pack(side=tk.LEFT, padx=5, pady=5)
        tk.Button(top_frame, text="Reset", command=self.reset_sliders).pack(side=tk.LEFT, padx=5, pady=5)

        # בחירת סוג אינטרפולציה
        self.interp_var = tk.StringVar(value="Bilinear")
        tk.Radiobutton(top_frame, text="Nearest Neighbor", variable=self.interp_var, value="NN", command=self.on_slider_change).pack(side=tk.LEFT)
        tk.Radiobutton(top_frame, text="Bilinear", variable=self.interp_var, value="Bilinear", command=self.on_slider_change).pack(side=tk.LEFT)

        self.canvas = tk.Canvas(self.root, bg="gray")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        sliders = tk.Frame(self.root)
        sliders.pack(side=tk.BOTTOM, fill=tk.X)

        self.rot_slider = tk.Scale(sliders, from_=-180, to=180, orient=tk.HORIZONTAL, label="Rotation", command=self.on_slider_change)
        self.rot_slider.pack(fill=tk.X)

        self.sx_slider = tk.Scale(sliders, from_=0.1, to=3.0, resolution=0.01, orient=tk.HORIZONTAL, label="Scale X", command=self.on_slider_change)
        self.sx_slider.set(1.0)
        self.sx_slider.pack(fill=tk.X)

        self.sy_slider = tk.Scale(sliders, from_=0.1, to=3.0, resolution=0.01, orient=tk.HORIZONTAL, label="Scale Y", command=self.on_slider_change)
        self.sy_slider.set(1.0)
        self.sy_slider.pack(fill=tk.X)

    def load_image(self):
        file_path = filedialog.askopenfilename()
        if not file_path: return
        img = cv2.imread(file_path)
        if img is None: return
        self.original_image = img
        self.show_on_canvas(img)

    def reset_sliders(self):
        self.rot_slider.set(0)
        self.sx_slider.set(1.0)
        self.sy_slider.set(1.0)

    def on_slider_change(self, _=None):
        if self.original_image is None: return

        angle = self.rot_slider.get()
        sx = self.sx_slider.get()
        sy = self.sy_slider.get()
        method = self.interp_var.get()

        # מדידת זמן ביצוע
        start = time.time()
        
        if method == "NN":
            transformed = warp_vectorized_nn(self.original_image, angle, sx, sy)
        else:
            transformed = warp_vectorized_bilinear(self.original_image, angle, sx, sy)
            
        end = time.time()
        print(f"Method: {method} | Time: {end - start:.4f} seconds | Resolution: {self.original_image.shape[1]}x{self.original_image.shape[0]}")

        self.show_on_canvas(transformed)

    def show_on_canvas(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        
        # התאמת גודל התצוגה לחלון
        max_h, max_w = 400, 400
        scale = min(max_w/w, max_h/h, 1.0)
        if scale < 1.0:
            img_rgb = cv2.resize(img_rgb, (int(w*scale), int(h*scale)))

        photo = ImageTk.PhotoImage(Image.fromarray(img_rgb))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=photo)
        self.canvas.image = photo

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageApp(root)
    root.mainloop()