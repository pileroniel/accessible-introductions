"""
Tests for my template generation (Algorithm 1 and the sentences). No model or image needed.
Run: python -m pytest tests   (or plain python tests/test_describe.py if pytest isn't installed)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.generation.describe import Describer, position_of  # noqa: E402  # pylint: disable=wrong-import-position

# the same alphabetical order ImageFolder gives my checkpoint
CLASSES = ["blazer", "cardigan", "coat", "dress", "hoodie", "jacket", "shirt_blouse", "sweater", "t_shirt", "tank_top"]
D = Describer(CLASSES)


def probs(**p):
    """I build a probability vector from class=probability pairs and spread the rest evenly."""
    rest = (1 - sum(p.values())) / (len(CLASSES) - len(p))
    return [p.get(c, rest) for c in CLASSES]


def test_confident_says_the_exact_garment():
    g = D.garment(probs(coat=0.8))
    assert (g["level"], g["label"], g["phrase"]) == ("specific", "coat", "a coat")


def test_unsure_within_outerwear_says_the_group_phrase():
    g = D.garment(probs(blazer=0.40, jacket=0.25, coat=0.10))
    assert (g["level"], g["label"], g["phrase"]) == ("group", "outerwear", "a jacket")
    assert g["confidence"] == 0.75


def test_unsure_across_groups_names_both():
    g = D.garment(probs(coat=0.40, dress=0.35))
    assert (g["level"], g["phrase"]) == ("either", "a coat or a dress")


def test_no_confidence_says_unknown():
    g = D.garment([0.1] * 10)
    assert g["level"] == "unknown" and g["phrase"] is None
    assert D.person_sentence(g) == "A person, but I can't tell what they are wearing."


def test_dress_group_has_one_class_so_it_skips_the_group_step():
    # dress is alone in its group, so a 0.5 dress must not be promoted to "group"
    g = D.garment(probs(dress=0.5, t_shirt=0.05))
    assert g["level"] != "group"


def test_positions():
    assert position_of([0, 0, 100, 10], 900) == "on the left"
    assert position_of([400, 0, 500, 10], 900) == "in the middle"
    assert position_of([800, 0, 900, 10], 900) == "on the right"


def test_summaries():
    assert D.summary([]) == "I don't see anyone in this picture."
    one = [{"garment": D.garment(probs(hoodie=0.9)), "description": "unused"}]
    assert D.summary(one) == "I can see one person. A person wearing a hoodie."
    left = D.garment(probs(coat=0.9))
    right = D.garment(probs(t_shirt=0.9))
    two = [{"garment": left, "description": D.person_sentence(left, "on the left")},
           {"garment": right, "description": D.person_sentence(right, "on the right")}]
    assert D.summary(two) == ("I can see two people. On the left, a person wearing a coat. "
                              "On the right, a person wearing a T-shirt.")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
