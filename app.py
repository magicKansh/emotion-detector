"""Web version: python app.py, then open http://127.0.0.1:5000"""
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from model import HIDDEN, classify, load_labels, load_tm_model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # reject uploads over 10 MB

model = load_tm_model()
labels = load_labels()


@app.route("/")
def index():
    return render_template("index.html", labels=[l for l in labels if l not in HIDDEN])


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No image sent"), 400
    try:
        results = classify(model, labels, Image.open(file.stream))
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file isn't an image I can read"), 400
    return jsonify(predictions=[{"label": l, "confidence": c} for l, c in results])


if __name__ == "__main__":
    app.run(debug=True)
