"""Loads the Teachable Machine model and runs predictions (shared by app.py and predict.py)."""
import os

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
# shortcut: the model still has these classes, we just hide them; retrain without them in Teachable Machine for a cleaner model
HIDDEN = {"Fear", "Surprise"}


def load_labels(path=os.path.join(HERE, "labels.txt")):
    # Teachable Machine writes lines like "0 Cat" -> keep just "Cat"
    with open(path, encoding="utf-8") as f:
        return [line.strip().split(" ", 1)[-1] for line in f if line.strip()]


def load_tm_model():
    from tensorflow.keras.models import load_model  # imported here so the labels/test code runs without TF

    # The export is called keras_model.h5, but the sample code says keras_Model.h5
    for name in ("keras_model.h5", "keras_Model.h5"):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            return load_model(path, compile=False)
    raise FileNotFoundError("Put keras_model.h5 (from your Teachable Machine export) in " + HERE)


def crop_face(image):
    """Crop to the biggest face, like the FER-2013 training photos. Returns the image unchanged if no face is found."""
    if min(image.size) < 100:  # already a close-up (FER photos are 48x48); cropping again would cut the face
        return image
    import cv2  # pip install opencv-python==4.8.1.78 (newer versions pull in a numpy that breaks TensorFlow 2.12)

    gray = np.asarray(image.convert("L"))
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():  # detector file missing from this OpenCV install
        return image
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return image
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(0.15 * w)  # a little margin so forehead and chin are in, like the training faces
    return image.crop((max(x - m, 0), max(y - m, 0), min(x + w + m, image.width), min(y + h + m, image.height)))


def classify(model, labels, image):
    """Return [(label, confidence 0-1), ...] sorted best first, for a PIL image."""
    image = crop_face(image.convert("RGB")).convert("L").convert("RGB")  # gray, because the training faces were gray
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    data = (np.asarray(image, dtype=np.float32) / 127.5) - 1  # same scaling Teachable Machine uses
    scores = model.predict(data[np.newaxis, ...], verbose=0)[0]
    kept = [(l, s) for l, s in zip(labels, scores.tolist()) if l not in HIDDEN]
    total = sum(s for _, s in kept) or 1.0  # rescale so the shown emotions add up to 100%
    return sorted(((l, s / total) for l, s in kept), key=lambda p: p[1], reverse=True)


if __name__ == "__main__":
    # Self-check with a fake model, no TensorFlow needed: python model.py
    class FakeModel:
        def predict(self, data, verbose=0):
            assert data.shape == (1, 224, 224, 3) and data.min() >= -1 and data.max() <= 1
            return np.array([[0.1, 0.7, 0.2]])

    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("0 Cat\n1 Dog\n2 Bird Watcher\n")
    labels = load_labels(f.name)
    assert labels == ["Cat", "Dog", "Bird Watcher"], labels
    result = classify(FakeModel(), labels, Image.new("RGB", (640, 480), "red"))
    assert result[0][0] == "Dog" and abs(result[0][1] - 0.7) < 1e-9, result
    hid = classify(FakeModel(), ["Happy", "Fear", "Sad"], Image.new("RGB", (64, 64)))
    assert [l for l, _ in hid] == ["Sad", "Happy"] and abs(sum(s for _, s in hid) - 1) < 1e-9, hid
    print("self-check passed:", result)
