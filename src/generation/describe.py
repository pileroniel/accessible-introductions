"""
My template natural-language generation. It turns the CNN's class probabilities into the phrase
and sentence the frontend reads out. It never looks at the image, so I can test it without a model.

My confidence fallback (Algorithm 1), applied to one person's probabilities:
  1. If my top class is confident enough, I say it ("a blazer").                     level "specific"
  2. Otherwise, if the classes in the top class's group add up to enough,
     I say the safer group phrase ("a jacket" for blazer/jacket/coat).               level "group"
  3. Otherwise, if my top two classes add up to enough, I name both
     ("a coat or a dress").                                                           level "either"
  4. Otherwise I say I can't tell, instead of presenting a guess as a fact.          level "unknown"

The spoken phrases and groups come from config/garment_classes.json, the same file my
training and metrics use, so a class renamed there is renamed everywhere.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = ROOT / "config" / "garment_classes.json"

# My thresholds for Algorithm 1. Label smoothing (0.1) keeps my CNN from ever being 100% sure,
# so these are lower than they would be for an unsmoothed model.
# TODO - tune these on the val set (pick the lowest thresholds that keep each level's precision high enough)
DESCRIBE_PARAMS = {
    "specific": 0.55,  # top class probability needed to name the exact garment
    "group": 0.60,     # summed probability of the top class's group needed to say the group phrase
    "either": 0.60,    # top-2 summed probability needed to say "X or Y"
}

# where a person stands, from the centre of their box, in thirds of the image width
POSITIONS = ("on the left", "in the middle", "on the right")
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def load_phrases(config_path=DEFAULT_CONFIG):
    """I read my class config and return (class to spoken phrase, class to group, group to spoken phrase)."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    spoken = {c: v["spoken"] for c, v in cfg["classes"].items()}
    group = {c: v["group"] for c, v in cfg["classes"].items()}
    return spoken, group, dict(cfg["group_spoken"])


class Describer:
    """I hold the phrases and thresholds once, so the app doesn't reread the config for every image."""

    def __init__(self, classes, config_path=DEFAULT_CONFIG, params=DESCRIBE_PARAMS):
        # classes must be in my checkpoint's order, because probability i belongs to classes[i]
        self.classes = list(classes)
        self.spoken, self.group, self.group_spoken = load_phrases(config_path)
        missing = [c for c in self.classes if c not in self.spoken]
        if missing:
            raise ValueError(f"Classes missing from {config_path}: {missing}")
        self.params = dict(params)

    def garment(self, probs):
        """I apply Algorithm 1 to one person's probabilities and return a JSON-ready dict with
        the class I'd say, the phrase, the level of certainty, the confidence behind it and the top 3."""
        probs = np.asarray(probs, dtype=float)
        order = np.argsort(probs)[::-1]
        top, second = self.classes[order[0]], self.classes[order[1]]
        p_top, p_second = float(probs[order[0]]), float(probs[order[1]])
        top3 = [{"class": self.classes[i], "probability": round(float(probs[i]), 3)} for i in order[:3]]

        # 1. confident in the exact garment
        if p_top >= self.params["specific"]:
            return self._result("specific", top, self.spoken[top], p_top, top3)

        # 2. confident in the group. I only use this when the group has more than one class,
        # otherwise it would just repeat step 1 with a lower bar.
        g = self.group[top]
        members = [i for i, c in enumerate(self.classes) if self.group[c] == g]
        p_group = float(probs[members].sum())
        if len(members) > 1 and p_group >= self.params["group"]:
            return self._result("group", g, self.group_spoken[g], p_group, top3)

        # 3. confident it's one of two garments
        if p_top + p_second >= self.params["either"]:
            phrase = f"{self.spoken[top]} or {self.spoken[second]}"
            return self._result("either", top, phrase, p_top + p_second, top3)

        # 4. not confident in anything
        return self._result("unknown", None, None, p_top, top3)

    @staticmethod
    def _result(level, label, phrase, confidence, top3):
        return {"level": level, "label": label, "phrase": phrase,
                "confidence": round(confidence, 3), "top3": top3}

    def person_sentence(self, garment, position=None, number=None):
        """I turn one person's garment result into a sentence. The number matches the numbered box
        drawn on the photo, so "Person 2" in the text is "2" on the picture.
        e.g. "Person 2, on the left, is wearing a coat." or, alone, "The person is wearing a coat"."""
        if number is None:
            who = "The person"
        else:
            who = f"Person {number}, {position}," if position else f"Person {number}"
        if garment["level"] == "unknown":
            # "Person 2, on the left," becomes "person 2, on the left," in the middle of my sentence
            return f"I can't tell what {who[0].lower()}{who[1:]} is wearing."
        if garment["level"] == "either":
            return f"{who} is wearing {garment['phrase']}, I'm not sure which."
        return f"{who} is wearing {garment['phrase']}."

    def summary(self, people):
        """I join everyone's sentences into the one paragraph a screen reader reads first.
        people must already be sorted left to right and numbered from 1 (their "id").
        1. With nobody, I say so
        2. With one person, I skip numbers and positions, which would only be noise
        3. With several, I describe everyone I can, then name the rest in one sentence,
           so a list of "I can't tell" sentences doesn't bury the useful ones"""
        n = len(people)
        if n == 0:
            return "I don't see anyone in this picture."
        if n == 1:
            return f"I can see one person. {self.person_sentence(people[0]['garment'])}"

        count = NUMBER_WORDS.get(n, str(n))
        known = [p for p in people if p["garment"]["level"] != "unknown"]
        unknown = [p for p in people if p["garment"]["level"] == "unknown"]
        if not known:
            return f"I can see {count} people, but I can't tell what any of them are wearing."

        parts = [f"I can see {count} people, numbered from left to right."]
        parts += [p["description"] for p in known]
        if len(unknown) == 1:
            p = unknown[0]
            parts.append(f"I can't tell what person {p['id']}, {p['position']}, is wearing.")
        elif unknown:
            ids = [str(p["id"]) for p in unknown]
            parts.append(f"I can't tell what people {', '.join(ids[:-1])} and {ids[-1]} are wearing.")
        return " ".join(parts)


def position_of(box, image_width):
    """I return "on the left", "in the middle" or "on the right" from the centre of an [x1, y1, x2, y2] box."""
    centre = (box[0] + box[2]) / 2
    third = min(int(3 * centre / image_width), 2)
    return POSITIONS[max(third, 0)]
