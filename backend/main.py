"""Serve NeuroVision and keep the trained weights server-side."""
import os, json, hashlib
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
import io
from functools import lru_cache
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, ImageOps
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "checkpoint.json").read_text())
CHECKPOINT = Path(os.getenv("NEUROVISION_MODEL_PATH", ROOT / "models" / SPEC["filename"]))

@lru_cache(maxsize=1)
def get_model():
    if not CHECKPOINT.exists():
        raise RuntimeError("Mount best_mobilenet.keras at NEUROVISION_MODEL_PATH or put it in backend/models")
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != SPEC["sha256"]:
        raise RuntimeError("Model checksum mismatch. Use the verified Colab checkpoint.")
    return tf.keras.models.load_model(CHECKPOINT, compile=False, safe_mode=True)

@asynccontextmanager
async def lifespan(app):
    get_model()
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/api/health")
def health():
    return {"ready": True, "model": "MobileNetV2"}

@app.post("/api/predict")
def predict(file: UploadFile):
    data = file.file.read(10485761)
    if len(data) > 10485760:
        raise HTTPException(413, "Image exceeds 10 MB")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > 16000000:
                raise HTTPException(413, "Image exceeds 16 MP")
            pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Invalid JPG or PNG")
    model = get_model()
    x = tf.image.resize(pixels, (224, 224))[None, ...]
    for layer in model.layers[:-4]:
        x = layer(x, training=False)
    pool, dense, dropout, output = model.layers[-4:]
    with tf.GradientTape() as tape:
        tape.watch(x)
        features = dropout(dense(pool(x)), training=False)
        logit = tf.matmul(features, output.kernel) + output.bias
        score = tf.sigmoid(logit)
        target = tf.where(score > .5, logit, -logit)
    grad = tape.gradient(target, x)
    cam = tf.nn.relu(tf.reduce_sum(x * tf.reduce_mean(grad, axis=(1,2)), axis=-1))
    cam = tf.math.divide_no_nan(cam, tf.reduce_max(cam))
    return {"score": float(score[0,0]), "heat": cam.numpy().flatten().tolist()}

dist = ROOT.parent / "dist"
if (dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
