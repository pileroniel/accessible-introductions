"""
Tests for my web server, with a fake pipeline so no models or GPU are needed.
Run: python -m pytest tests   (or plain python tests/test_api.py if pytest isn't installed)
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient  # noqa: E402  # pylint: disable=wrong-import-position
from PIL import Image  # noqa: E402  # pylint: disable=wrong-import-position

from app.api.main import MAX_SIDE, create_app  # noqa: E402  # pylint: disable=wrong-import-position


class FakePipeline:
    """I stand in for the real pipeline and remember the image size I was given."""
    def describe(self, img):
        self.size = img.size
        return {"summary": "I can see one person. A person wearing a coat.", "people_count": 1,
                "image_size": list(img.size), "people": []}


def jpeg(w, h, exif_rotation=None):
    buf = io.BytesIO()
    img = Image.new("RGB", (w, h), "yellow")
    if exif_rotation:
        exif = Image.Exif()
        exif[0x0112] = exif_rotation  # EXIF orientation tag; 6 means "rotate 90 degrees to display"
        img.save(buf, "JPEG", exif=exif)
    else:
        img.save(buf, "JPEG")
    return buf.getvalue()


fake = FakePipeline()
client = TestClient(create_app(pipeline=fake))


def test_page_and_health():
    assert "Accessible Introductions" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/health").json() == {"ok": True}


def test_describe_returns_the_pipeline_json():
    r = client.post("/api/describe", files={"photo": ("p.jpg", jpeg(400, 300), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["summary"].startswith("I can see one person")
    assert "time_ms" in r.json()


def test_phone_photo_is_turned_upright_and_shrunk():
    # a sideways 4000x3000 photo tagged "rotate 90" should reach my pipeline as portrait, at most MAX_SIDE
    client.post("/api/describe", files={"photo": ("p.jpg", jpeg(4000, 3000, exif_rotation=6), "image/jpeg")})
    w, h = fake.size
    assert h > w and max(w, h) == MAX_SIDE


def test_bad_uploads_get_a_readable_error():
    r = client.post("/api/describe", files={"photo": ("notes.txt", b"not a photo", "text/plain")})
    assert r.status_code == 400 and "couldn't read" in r.json()["detail"]
    r = client.post("/api/describe", files={"photo": ("empty.jpg", b"", "image/jpeg")})
    assert r.status_code == 400


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
