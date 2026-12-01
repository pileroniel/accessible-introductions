"""
My end-to-end pipeline for one image: detect people, classify each person's garment, describe it.
The dict that describe() returns is exactly what my API sends to the frontend as JSON.

  1. YOLO finds the people (src/detection/person.py)
  2. My fine-tuned ResNet-50 gives garment probabilities for each person's crop (src/classification/cnn.py)
  3. My templates turn those probabilities into phrases and sentences (src/generation/describe.py)

What the frontend receives (one entry in "people" per person, sorted left to right):
{
  "summary": "I can see two people. On the left, a person wearing a coat. On the right, ...",
  "people_count": 2,
  "image_size": [width, height],
  "people": [
    {
      "id": 1,
      "position": "on the left",
      "box": [x1, y1, x2, y2],                 # pixels in the original image, for drawing or focusing
      "detection_confidence": 0.91,
      "garment": {
        "level": "specific",                   # specific | group | either | unknown
        "label": "coat",                       # class or group name, null when unknown
        "phrase": "a coat",                    # what the sentence says, null when unknown
        "confidence": 0.82,                    # probability behind the phrase
        "top3": [{"class": "coat", "probability": 0.82}, ...]
      },
      "description": "On the left, a person wearing a coat."
    }
  ],
  "model": {"detector": "yolo26n.pt", "classifier": "resnet50_cnn_full_8.pt"}
}
The frontend should read "summary" aloud (or put it in an aria-live region) and can use
"people" for per-person detail. It shouldn't build its own sentences from the numbers.
"""
from pathlib import Path

from PIL import Image

from src.classification.cnn import load_checkpoint, predict_image
from src.detection.person import DEFAULT_WEIGHTS, DETECT_PARAMS, detect_people, load_detector
from src.generation.describe import DEFAULT_CONFIG, Describer, position_of

ROOT = Path(__file__).resolve().parent.parent.parent
# my best run so far (reports/cnn_full_8: 68.5% test accuracy, 80.8% group-level)
DEFAULT_CHECKPOINT = ROOT / "models" / "checkpoints" / "resnet50_cnn_full_8.pt"


class Pipeline:
    """I load both models once at start-up; the app then calls describe() for every image."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, detector_weights=DEFAULT_WEIGHTS,
                 config_path=DEFAULT_CONFIG, device=None):
        self.checkpoint, self.detector_weights = Path(checkpoint), Path(detector_weights)
        self.detector = load_detector(self.detector_weights)
        self.model, classes, self.transform = load_checkpoint(self.checkpoint, device)
        self.describer = Describer(classes, config_path)

    def describe(self, img: Image.Image, detect_params=DETECT_PARAMS) -> dict:
        """I run the whole pipeline on one PIL image and return the frontend's JSON-ready dict."""
        img = img.convert("RGB")
        people = detect_people(self.detector, img, detect_params)
        # left to right, so the spoken order matches what's in front of the user
        people.sort(key=lambda d: d["box"][0] + d["box"][2])

        out = []
        for i, d in enumerate(people, start=1):
            probs = predict_image(self.model, d["crop"], self.transform)
            garment = self.describer.garment(probs)
            position = position_of(d["box"], img.width)
            out.append({"id": i, "position": position, "box": d["box"],
                        "detection_confidence": d["detection_confidence"], "garment": garment,
                        "description": self.describer.person_sentence(
                            garment, position, number=i if len(people) > 1 else None)})

        return {"summary": self.describer.summary(out), "people_count": len(out),
                "image_size": [img.width, img.height], "people": out,
                "model": {"detector": self.detector_weights.name, "classifier": self.checkpoint.name}}

    def describe_path(self, path) -> dict:
        """I open an image file and describe it."""
        with Image.open(path) as img:
            return self.describe(img)
