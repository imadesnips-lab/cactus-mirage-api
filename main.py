
import os
import time
import secrets
import logging
import threading

import cactus
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.responses import JSONResponse

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cactus-mirage")

vision = None
model_lock = threading.Lock()

API_KEY = os.getenv("API_KEY")
MAX_FILE_SIZE = 10 * 1024 * 1024


def get_model():
    global vision

    if vision is None:
        with model_lock:
            if vision is None:
                logger.info("Loading Cactus Mirage model...")
                start = time.perf_counter()

                vision = cactus.Mirage()

                elapsed = time.perf_counter() - start
                logger.info("Model loaded in %.2f seconds", elapsed)

    return vision


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Cactus Mirage API")

    # Preload model when server starts.
    get_model()

    logger.info("Cactus Mirage is ready")

    yield


app = FastAPI(
    title="Cactus Mirage API",
    description="Image understanding powered by Cactus Mirage",
    version="1.1.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "status": "online",
        "service": "Cactus Mirage API",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": vision is not None
    }


@app.post("/analyze")
def analyze_image(
    file: UploadFile = File(...),
    x_api_key: str = Header(default="")
):
    start = time.perf_counter()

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

    try:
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

        # Model inference
        with model_lock:
            model = get_model()

            inference_start = time.perf_counter()
            result = model.describe(image_data)
            inference_time = (
                time.perf_counter() - inference_start
            ) * 1000

        total_time = (
            time.perf_counter() - start
        ) * 1000

        logger.info(
            "Analysis completed | Inference: %.2f ms | Total: %.2f ms",
            inference_time,
            total_time
        )

        return JSONResponse(
            content={
                "success": True,
                "result": result,
                "performance": {
                    "inference_ms": round(inference_time, 2),
                    "total_ms": round(total_time, 2)
                }
            },
            headers={
                "X-Inference-Time-ms": str(round(inference_time, 2)),
                "X-Total-Time-ms": str(round(total_time, 2))
            }
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Image analysis failed")

        raise HTTPException(
            status_code=500,
            detail="Image analysis failed"
        )

    finally:
        file.file.close()
