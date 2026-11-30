# How Are You Feeling? — a Teachable Machine emotion detector

A Flask web app (plus a console version) that uses a face-emotion model I trained (Happy, Sad, Angry, Neutral, Fear, Surprise, using FER-2013 face photos) with
[Teachable Machine](https://teachablemachine.withgoogle.com/). Upload a photo or take one
with your webcam, and the app shows what the model thinks it is, with a confidence bar for every class.

## Setup (Windows, VS Code terminal)

1. The model (`keras_model.h5` and `labels.txt`) is already in this folder.
2. Create and activate a Python 3.11 virtual environment:
   ```
   py -3.11 -m venv venv
   venv\Scripts\activate
   ```
   (If you get a permission error, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.)
3. Install the libraries (with `(venv)` showing):
   ```
   pip install tensorflow==2.12 pillow numpy flask
   ```

## Run it

- **Web app:** `python app.py`, then open http://127.0.0.1:5000
- **Console app:** `python predict.py` (it asks for an image path), or `python predict.py my_photo.jpg`
- **Self-check (no model needed):** `python model.py`

## Files

| File | What it does |
|------|--------------|
| `model.py` | Loads the model and labels, resizes the image to 224×224, runs the prediction |
| `app.py` | Flask web server: shows the page and answers `/predict` |
| `templates/index.html` | The web page: upload / webcam buttons and the result bars |
| `predict.py` | Console version of the same thing |
