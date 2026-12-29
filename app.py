import os
import uuid

import numpy as np
from flask import Flask, render_template, request, redirect, url_for, send_file, abort, flash
from PIL import Image

import filters

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

MAX_SIDE = 1200

app = Flask(__name__)
app.secret_key = "dip-project"
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

FILTER_GROUPS = [
    ("Convert to grayscale", [
        ("gray", "RGB to Gray (0.299R + 0.587G + 0.114B)"),
    ]),
    ("Black & white (binary)", [
        ("threshold", "Thresholding"),
    ]),
    ("Brighter / darker", [
        ("brightness", "Add bias and clip 0-255"),
    ]),
    ("Improve contrast", [
        ("stretch", "Contrast stretching"),
        ("equalize", "Histogram equalization"),
    ]),
    ("Fix dark / bright image", [
        ("gamma", "Gamma correction"),
    ]),
    ("Remove noise", [
        ("median", "Median filter"),
        ("average", "Average filter"),
    ]),
    ("Blur / smooth", [
        ("average", "Average filter"),
        ("gaussian", "Gaussian filter"),
        ("butter_low", "Butterworth low pass (FFT)"),
    ]),
    ("Detect edges", [
        ("sobel", "Sobel"),
        ("laplacian", "Laplacian"),
    ]),
    ("Sharpen", [
        ("sharpen", "Butterworth high pass sharpening"),
    ]),
    ("Frequency filters", [
        ("ideal_low", "Ideal low pass"),
        ("gauss_low", "Gaussian low pass (FFT)"),
        ("ideal_high", "Ideal high pass"),
        ("gauss_high", "Gaussian high pass (FFT)"),
    ]),
    ("Separate objects (segmentation)", [
        ("edge_segment", "Edge segmentation + hole filling"),
        ("knn_segment", "KNN color segmentation"),
    ]),
]


def paths(token):
    return (os.path.join(UPLOAD_DIR, token + "_original.png"),
            os.path.join(UPLOAD_DIR, token + "_current.png"),
            os.path.join(UPLOAD_DIR, token + "_steps.txt"))


def load_image(path):
    img = Image.open(path)
    if img.mode == "1":
        img = img.convert("L")
    elif img.mode != "L":
        img = img.convert("RGB")
    return np.array(img)


def save_image(arr, path):
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def read_steps(token):
    _, _, step_path = paths(token)
    if not os.path.exists(step_path):
        return []
    with open(step_path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def write_steps(token, steps):
    _, _, step_path = paths(token)
    with open(step_path, "w") as f:
        for s in steps:
            f.write(s + "\n")


def label_of(choice):
    for group, items in FILTER_GROUPS:
        for value, label in items:
            if value == choice:
                return group + " - " + label
    return choice


def apply_choice(choice, img, p):
    if choice == "gray":
        return filters.convert_to_gray(img)
    if choice == "threshold":
        return filters.binary_threshold(img, p["threshold"])
    if choice == "brightness":
        return filters.adjust_brightness(img, p["bias"])
    if choice == "stretch":
        return filters.contrast_stretch(img)
    if choice == "equalize":
        return filters.histogram_equalization(img)
    if choice == "gamma":
        return filters.gamma_correction(img, p["gamma"])
    if choice == "median":
        return filters.median_filter(img, p["size"])
    if choice == "average":
        return filters.average_filter(img, p["size"])
    if choice == "gaussian":
        return filters.gaussian_filter(img, p["size"])
    if choice == "butter_low":
        return filters.butterworth_lowpass(img, p["cutoff"])
    if choice == "sobel":
        return filters.sobel_edges(img)
    if choice == "laplacian":
        return filters.laplacian_edges(img)
    if choice == "sharpen":
        return filters.butterworth_sharpen(img, p["cutoff"])
    if choice == "ideal_low":
        return filters.ideal_lowpass(img, p["cutoff"])
    if choice == "gauss_low":
        return filters.gaussian_lowpass(img, p["cutoff"])
    if choice == "ideal_high":
        return filters.ideal_highpass(img, p["cutoff"])
    if choice == "gauss_high":
        return filters.gaussian_highpass(img, p["cutoff"])
    if choice == "edge_segment":
        return filters.edge_segmentation(img, p["threshold"], p["size"])
    if choice == "knn_segment":
        return filters.knn_segmentation(img, p["segments"])
    raise ValueError("unknown filter")


def read_params(form):
    def num(name, default, low, high, cast=float):
        try:
            v = cast(form.get(name, default))
        except (TypeError, ValueError):
            v = default
        return max(low, min(high, v))

    return {
        "threshold": num("threshold", 128, 0, 255, int),
        "gamma": num("gamma", 0.5, 0.05, 5.0),
        "bias": num("bias", 40, -255, 255, int),
        "size": num("size", 3, 3, 9, int),
        "cutoff": num("cutoff", 30, 2, 200, int),
        "segments": num("segments", 4, 2, 8, int),
        "amount": num("amount", 0.05, 0.001, 0.3),
    }


def start_session(img):
    if img.mode == "1":
        img = img.convert("L")
    elif img.mode != "L":
        img = img.convert("RGB")

    w, h = img.size
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / float(max(w, h))
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    token = uuid.uuid4().hex
    original, current, _ = paths(token)
    img.save(original)
    img.save(current)
    write_steps(token, [])
    return token


def version(path):
    if os.path.exists(path):
        return int(os.path.getmtime(path) * 1000)
    return 0


@app.route("/")
def index():
    return render_template("index.html", groups=FILTER_GROUPS, token=None)


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("image")
    if file is None or file.filename == "":
        flash("Please choose an image first.")
        return redirect(url_for("index"))

    name = file.filename.lower()
    if not (name.endswith(".jpg") or name.endswith(".jpeg") or name.endswith(".png")):
        flash("Only JPG and PNG files are allowed.")
        return redirect(url_for("index"))

    try:
        img = Image.open(file.stream)
        img.load()
    except Exception:
        flash("This file could not be read as an image.")
        return redirect(url_for("index"))

    token = start_session(img)
    return redirect(url_for("work", token=token))


@app.route("/sample", methods=["POST"])
def sample():
    path = os.path.join(BASE_DIR, "sample.jpg")
    if not os.path.exists(path):
        flash("The sample image was not found in the project folder.")
        return redirect(url_for("index"))
    img = Image.open(path)
    img.load()
    token = start_session(img)
    return redirect(url_for("work", token=token))


@app.route("/sample-preview")
def sample_preview():
    path = os.path.join(BASE_DIR, "sample.jpg")
    if not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype="image/jpeg")


@app.route("/work/<token>")
def work(token):
    original, current, _ = paths(token)
    if not os.path.exists(original):
        abort(404)
    img = Image.open(current)
    return render_template(
        "index.html",
        groups=FILTER_GROUPS,
        token=token,
        width=img.size[0],
        height=img.size[1],
        original_v=version(original),
        current_v=version(current),
        steps=read_steps(token),
        selected=request.args.get("sel", ""),
    )


@app.route("/apply", methods=["POST"])
def apply():
    token = request.form.get("token", "")
    original, current, _ = paths(token)
    if not os.path.exists(original):
        abort(404)

    choice = request.form.get("choice", "")
    params = read_params(request.form)
    img = load_image(current)
    try:
        result = apply_choice(choice, img, params)
    except ValueError:
        flash("Please pick a filter from the list.")
        return redirect(url_for("work", token=token))
    except Exception as exc:
        flash("This filter failed on this image: " + str(exc))
        return redirect(url_for("work", token=token))

    save_image(result, current)
    steps = read_steps(token)
    steps.append(label_of(choice))
    write_steps(token, steps)
    return redirect(url_for("work", token=token, sel=choice))


@app.route("/noise", methods=["POST"])
def noise():
    token = request.form.get("token", "")
    original, current, _ = paths(token)
    if not os.path.exists(original):
        abort(404)
    params = read_params(request.form)
    img = load_image(current)
    result = filters.add_salt_pepper(img, params["amount"])
    save_image(result, current)
    steps = read_steps(token)
    steps.append("Add salt & pepper noise")
    write_steps(token, steps)
    return redirect(url_for("work", token=token))


@app.route("/reset", methods=["POST"])
def reset():
    token = request.form.get("token", "")
    original, current, _ = paths(token)
    if not os.path.exists(original):
        abort(404)
    Image.open(original).save(current)
    write_steps(token, [])
    return redirect(url_for("work", token=token))


@app.route("/download/<token>")
def download(token):
    original, current, _ = paths(token)
    if not os.path.exists(current):
        abort(404)
    return send_file(current, as_attachment=True, download_name="result.png",
                     mimetype="image/png")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
