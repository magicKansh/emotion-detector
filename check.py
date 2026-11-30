"""Accuracy test on photos the model never trained on.

Usage:  python check.py "C:\\path\\to\\fer2013\\test"
The folder must contain one subfolder per emotion (angry, happy, neutral, sad, ...), like the FER-2013 download.
"""
import os
import sys
from collections import Counter

from PIL import Image

from model import HIDDEN, classify, load_labels, load_tm_model

root = sys.argv[1]
model, labels = load_tm_model(), load_labels()
by_lower = {l.lower(): l for l in labels if l not in HIDDEN}
total_right = total = 0

for folder in sorted(os.listdir(root)):
    label = by_lower.get(folder.lower())
    if label is None:
        continue  # e.g. disgust, fear, surprise
    files = sorted(os.listdir(os.path.join(root, folder)))[:100]  # 100 per emotion is enough and fast
    guesses = Counter(classify(model, labels, Image.open(os.path.join(root, folder, f)))[0][0] for f in files)
    right = guesses[label]
    total_right, total = total_right + right, total + len(files)
    print(f"{label:<8} {right}/{len(files)} right   guessed as: {dict(guesses.most_common())}")

print(f"\nOverall: {total_right}/{total} = {total_right / max(total, 1):.0%}  (random guessing would be {1 / len(by_lower):.0%})")
