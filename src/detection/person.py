"""
A person detector for the inference pipeline. yolo_trial.py was my first experiment and
runs as soon as it's imported, so the app uses this module instead.

Docs: https://docs.ultralytics.com/modes/predict/
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_WEIGHTS = ROOT / "yolo26n.pt"

DETECT_PARAMS = {
    "conf": 0.4,           # YOLO confidence needed to count a box as a person
    "min_height": 0.15,    # I skip people shorter than this fraction of the image; too far away to describe
    "pad": 0.05,           # I widen each crop by this fraction so sleeves and hems at the edge aren't cut off
    "max_people": 6,       # more than this is a crowd; a long list would be too much to listen to
}
PERSON = 0  # COCO class id for "person"


def load_detector(weights=DEFAULT_WEIGHTS):
    """I load YOLO once, so the app doesn't reload the weights for every image."""
    from ultralytics import YOLO  # imported here so my text-only code and tests don't need ultralytics
    return YOLO(str(weights))


def detect_people(detector, img: Image.Image, p=DETECT_PARAMS):
    """I return the people in one image, biggest first, as dicts with an [x1, y1, x2, y2] box,
    YOLO's confidence and a padded crop for my classifier.
    1. Run YOLO for the person class only
    2. Drop people too small to describe
    3. Keep the biggest max_people (the nearest people are usually the ones in the conversation)
    4. Crop each one with a little padding"""
    img = img.convert("RGB")
    w, h = img.size
    result = detector(img, classes=[PERSON], conf=p["conf"], verbose=False)[0]
    people = []
    for box, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
        x1, y1, x2, y2 = box
        if (y2 - y1) / h < p["min_height"]:
            continue
        people.append({"box": [round(v) for v in box], "detection_confidence": round(conf, 3)})

    people.sort(key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]), reverse=True)
    people = people[:p["max_people"]]

    for d in people:
        x1, y1, x2, y2 = d["box"]
        dx, dy = p["pad"] * (x2 - x1), p["pad"] * (y2 - y1)
        d["crop"] = img.crop((max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy)))
    return people
