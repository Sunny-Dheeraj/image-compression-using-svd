from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename
import numpy as np
import cv2
import os
import time

# ============================================================
# App Configuration
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

UPLOAD_FOLDER = STATIC_DIR
MAX_IMAGE_SIDE = 1024
DEFAULT_ENERGY = 0.97

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR
)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================================================
# Image Utilities
# ============================================================

def resize_image(img: np.ndarray, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img

    scale = max_side / max(h, w)
    return cv2.resize(
        img,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA
    )


def energy_based_rank(matrix: np.ndarray, energy: float) -> int:
    singular_vals = np.linalg.svd(matrix, compute_uv=False)
    cumulative_energy = np.cumsum(singular_vals ** 2)
    total_energy = cumulative_energy[-1]
    return int(np.searchsorted(cumulative_energy, energy * total_energy) + 1)


def svd_theoretical_size(m: int, n: int, k: int, bytes_per_val: int = 8) -> float:
    return 3 * k * (m + n + 1) * bytes_per_val


def compress_image_svd(
    img_rgb: np.ndarray,
    k: int,
    output_prefix: str,
    jpeg_quality: int = 95
) -> dict:

    height, width = img_rgb.shape[:2]
    normalized = img_rgb.astype(np.float32) / 255.0

    compressed_channels = []
    for channel in range(3):
        U, S, Vt = np.linalg.svd(normalized[:, :, channel], full_matrices=False)
        k_eff = min(k, len(S))
        compressed = U[:, :k_eff] @ np.diag(S[:k_eff]) @ Vt[:k_eff, :]
        compressed_channels.append(compressed)

    compressed_img = np.clip(
        np.stack(compressed_channels, axis=2) * 255, 0, 255
    ).astype(np.uint8)

    png_name = f"{output_prefix}_k{k}.png"
    jpg_name = f"{output_prefix}_k{k}.jpg"

    png_path = os.path.join(UPLOAD_FOLDER, png_name)
    jpg_path = os.path.join(UPLOAD_FOLDER, jpg_name)

    cv2.imwrite(png_path, cv2.cvtColor(compressed_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(
        jpg_path,
        cv2.cvtColor(compressed_img, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    )

    png_kb = round(os.path.getsize(png_path) / 1024, 2)
    jpg_kb = round(os.path.getsize(jpg_path) / 1024, 2)
    theoretical_kb = round(
        svd_theoretical_size(height, width, k) / 1024, 2
    )

    original_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    psnr = round(cv2.PSNR(original_bgr, cv2.imread(png_path)), 2)

    return {
        "k": k,
        "png_url": url_for("static", filename=png_name),
        "jpg_url": url_for("static", filename=jpg_name),
        "png_kb": png_kb,
        "jpg_kb": jpg_kb,
        "theoretical_kb": theoretical_kb,
        "psnr": psnr,
    }

# ============================================================
# Routes
# ============================================================

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    file = request.files.get("image")
    if not file:
        return render_template("index.html", error="No image uploaded.")

    energy = float(request.form.get("energy", DEFAULT_ENERGY))
    auto_mode = request.form.get("auto_k") == "1"
    k_list_raw = request.form.get("k_list", "")

    filename = secure_filename(file.filename)
    timestamp = int(time.time())
    output_prefix = f"{os.path.splitext(filename)[0]}_{timestamp}"

    image_array = np.frombuffer(file.read(), np.uint8)
    bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    rgb = resize_image(rgb)
    h, w = rgb.shape[:2]

    original_name = f"{output_prefix}_original.png"
    original_path = os.path.join(UPLOAD_FOLDER, original_name)
    cv2.imwrite(original_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    original_kb = round(os.path.getsize(original_path) / 1024, 2)

    # -------------------- k Selection --------------------

    if auto_mode:
        R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        L = 0.2126 * R + 0.7152 * G + 0.0722 * B

        ks = {
            energy_based_rank(R, energy),
            energy_based_rank(G, energy),
            energy_based_rank(B, energy),
            energy_based_rank(L, energy),
        }

        min_k = max(8, int(0.01 * min(h, w)))
        ks = sorted(max(min_k, min(k, min(h, w))) for k in ks)

    else:
        ks = sorted({
            int(x.strip())
            for x in k_list_raw.split(",")
            if x.strip().isdigit()
        } or {10, 20, 50, 100})

    # -------------------- Compression --------------------

    results = [
        compress_image_svd(rgb, k, output_prefix)
        for k in ks
    ]

    return render_template(
        "index.html",
        original_url=url_for("static", filename=original_name),
        original_kb=original_kb,
        resolution=f"{w} × {h}",
        results=results,
        ks=ks,
    )

# ============================================================

if __name__ == "__main__":
    app.run(debug=True)
