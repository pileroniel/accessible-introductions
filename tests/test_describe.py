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
    assert D.person_sentence(g) == "I can't tell what the person is wearing."
    assert D.person_sentence(g, "on the left", 2) == "I can't tell what person 2, on the left, is wearing."


def test_dress_group_has_one_class_so_it_skips_the_group_step():
    # dress is alone in its group, so a 0.5 dress must not be promoted to "group"
    g = D.garment(probs(dress=0.5, t_shirt=0.05))
    assert g["level"] != "group"


def test_positions():
    assert position_of([0, 0, 100, 10], 900) == "on the left"
    assert position_of([400, 0, 500, 10], 900) == "in the middle"
    assert position_of([800, 0, 900, 10], 900) == "on the right"


def person(i, position, **p):
    """I build one numbered person the way my pipeline does."""
    g = D.garment(probs(**p) if p else [0.1] * 10)
    return {"id": i, "position": position, "garment": g, "description": D.person_sentence(g, position, i)}


def test_summaries():
    assert D.summary([]) == "I don't see anyone in this picture."
    one = [{"garment": D.garment(probs(hoodie=0.9)), "description": "unused"}]
    assert D.summary(one) == "I can see one person. The person is wearing a hoodie."
    two = [person(1, "on the left", coat=0.9), person(2, "on the right", t_shirt=0.9)]
    assert D.summary(two) == ("I can see two people, numbered from left to right. "
                              "Person 1, on the left, is wearing a coat. "
                              "Person 2, on the right, is wearing a T-shirt.")


def test_unknown_people_are_grouped_at_the_end():
    five = [person(1, "in the middle"), person(2, "in the middle"), person(3, "on the right", blazer=0.8),
            person(4, "on the right"), person(5, "on the right", tank_top=0.40, cardigan=0.35)]
    assert D.summary(five) == ("I can see five people, numbered from left to right. "
                               "Person 3, on the right, is wearing a blazer. "
                               "Person 5, on the right, is wearing a tank top or a cardigan, I'm not sure which. "
                               "I can't tell what people 1, 2 and 4 are wearing.")
    lone = [person(1, "on the left", coat=0.9), person(2, "on the right")]
    assert D.summary(lone).endswith("I can't tell what person 2, on the right, is wearing.")
    none = [person(1, "on the left"), person(2, "on the right")]
    assert D.summary(none) == "I can see two people, but I can't tell what any of them are wearing."

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
