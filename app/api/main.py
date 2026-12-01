"""
My web server. It serves the page in app/web and runs my inference pipeline on uploaded photos.

Run from the repo root, in the senior-project env:
    python -m app.api.main
Then open http://localhost:8000 on this laptop, or http://<laptop IP>:8000 on a phone on the same Wi-Fi
(ipconfig shows the laptop's IPv4 address; Windows may ask to let Python through the firewall).

Endpoints:
    GET  /              my page (app/web/index.html)
    POST /api/describe  one photo in (form field "photo"), the pipeline's JSON out (see src/inference/pipeline.py)
    GET  /api/health    whether my models are loaded

Privacy: I keep each upload in memory only for the request and never write it to disk.

Docs: https://fastapi.tiangolo.com/tutorial/request-files/
"""
import io
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent.parent
WEB = ROOT / "app" / "web"

MAX_UPLOAD_MB = 15    # phone photos are usually 2 to 6 MB
MAX_SIDE = 1600       # I shrink bigger photos first; YOLO and my CNN work at much lower sizes anyway


def prepare_image(data: bytes) -> Image.Image:
    """I turn the uploaded bytes into an upright RGB image.
    1. Open it, or raise 400 if it isn't an image PIL can read
    2. Apply the EXIF rotation, because phones save portrait photos sideways plus a "rotate me" tag
    3. Shrink it so the longest side is at most MAX_SIDE"""
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, "I couldn't read that file as a photo. Please try a JPEG or PNG.") from e
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def create_app(pipeline=None) -> FastAPI:
    """I build the app. Tests pass in a fake pipeline; otherwise I load the real models at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            from src.inference.pipeline import Pipeline  # imported here so tests don't need torch
            print("Loading models...")
            app.state.pipeline = Pipeline()
            print("Models loaded.")
        yield

    app = FastAPI(title="Accessible Introductions", lifespan=lifespan)
    app.state.pipeline = pipeline
    # my GPU has 4 GB, so I describe one photo at a time instead of letting requests overlap
    lock = threading.Lock()

    @app.get("/api/health")
    def health(request: Request):
        return {"ok": request.app.state.pipeline is not None}

    # a plain def (not async) so FastAPI runs it in a worker thread and the server stays responsive
    @app.post("/api/describe")
    def describe(request: Request, photo: UploadFile = File(...)):
        data = photo.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"That photo is over {MAX_UPLOAD_MB} MB. Please try a smaller one.")
        if not data:
            raise HTTPException(400, "The upload was empty. Please take or choose a photo again.")
        img = prepare_image(data)
        t0 = time.perf_counter()
        with lock:
            result = request.app.state.pipeline.describe(img)
        result["time_ms"] = round((time.perf_counter() - t0) * 1000)
        return result

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    # 0.0.0.0 so my phone on the same Wi-Fi can reach the laptop, not only the laptop itself
    uvicorn.run(app, host="0.0.0.0", port=8000)
