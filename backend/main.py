"""Optional local API. Only load a trusted, owner-supplied checkpoint."""
import io
from functools import lru_cache
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, ImageOps
import tensorflow as tf

app = FastAPI()
CHECKPOINT = Path(__file__).parent / "models" / "best_mobilenet.keras"

@lru_cache(maxsize=1)
def get_model():
    if not CHECKPOINT.exists():
        raise HTTPException(503, "Place best_mobilenet.keras in backend/models")
    return tf.keras.models.load_model(CHECKPOINT, compile=False, safe_mode=True)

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
