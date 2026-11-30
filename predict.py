"""Console version: python predict.py path/to/image.jpg  (or run with no argument to be asked)."""
import sys

from PIL import Image

from model import classify, load_labels, load_tm_model

model = load_tm_model()
labels = load_labels()

paths = sys.argv[1:]
while True:
    path = paths.pop(0) if paths else input("\nImage path (or q to quit): ").strip().strip('"')
    if path.lower() in ("q", "quit", ""):
        break
    try:
        results = classify(model, labels, Image.open(path))
    except (OSError, ValueError) as e:
        print("Could not read that image:", e)
        continue
    best, conf = results[0]
    print(f"\nI think this is: {best} ({conf:.0%} sure)")
    for label, score in results:
        print(f"  {label:<20} {'#' * round(score * 30):<30} {score:.0%}")
