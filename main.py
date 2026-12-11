
import os
import secrets
import threading

import cactus
from fastapi import FastAPI, UploadFile, File, Header, HTTPException

app = FastAPI(
    title="Cactus Mirage API",
    description="Image understanding powered by Cactus Mirage",
    version="1.0.0"
)

vision = None
model_lock = threading.Lock()

API_KEY = os.getenv("API_KEY")
MAX_FILE_SIZE = 10 * 1024 * 1024


def get_model():
    global vision

    if vision is None:
        vision = cactus.Mirage()

    return vision


@app.get("/")
def home():
    return {
        "status": "online",
        "service": "Cactus Mirage API",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze")
def analyze_image(
    file: UploadFile = File(...),
    x_api_key: str = Header(default="")
):
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="API_KEY is not configured"
        )

    if not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="Only JPEG, PNG and WEBP images are supported"
        )

    image_data = file.file.read(MAX_FILE_SIZE + 1)

    if len(image_data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 10 MB"
        )

    if not image_data:
        raise HTTPException(
            status_code=400,
            detail="Empty image"
        )

    try:
        # Keep inference serialized to limit memory use.
        with model_lock:
            model = get_model()
            result = model.describe(image_data)

        return {
            "success": True,
            "result": result
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Image analysis failed"
        )

    finally:
        file.file.close()

