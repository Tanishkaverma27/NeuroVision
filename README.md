# NeuroVision

NeuroVision classifies a single de-identified brain MRI slice using MobileNetV2. React displays the two scores and a Grad-CAM overlay. This educational prototype cannot check whether an image is an MRI, diagnose disease or outline tumor boundaries.

## Run on Windows

In the existing project folder, stop the old server with Ctrl+C and run these commands in PowerShell with Node.js 22.12 or newer installed.

    git pull --ff-only origin main
    npm.cmd ci
    npm.cmd run dev

Open the address printed by Vite. Wait for **Model ready**, select **Browse files**, choose a JPG or PNG and select **Analyze scan**. The model loads automatically on every refresh.

The first launch checks for the original verified checkpoint in this order.

1. backend/models/best_mobilenet.keras
2. Your Windows home folder under Downloads/best_mobilenet (1).keras
3. Your Windows home folder under Downloads/best_mobilenet.keras

Only the exact matching Colab export is copied from Downloads to backend/models. The original stays in Downloads. If your download is elsewhere, put it in backend/models as best_mobilenet.keras once and restart. The expected size and SHA-256 digest are in backend/checkpoint.json. The model, scans and dataset are excluded from GitHub. Other developers need an authorized copy of the checkpoint.

In development, Vite serves the checkpoint over loopback and TensorFlow.js processes images in the browser. Keep the development server on localhost. Clear an old VITE_INFERENCE=api override to use this mode.

## Serve the built site with FastAPI

Production uses FastAPI for both the React site and inference. Run the following commands in the project root with Node.js, Python 3.12 and the checkpoint installed. For a fresh installation run npm.cmd ci first.

    npm.cmd run build
    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
    .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/ for the full application. GET /api/health confirms startup. POST /api/predict accepts a multipart file field named file. The server loads the model once per process at startup. Images go to the server in this mode. The app does not persist prediction history across refreshes.

For a separate hosting environment, mount the trusted checkpoint on persistent storage and set NEUROVISION_MODEL_PATH to its absolute file path. Build the frontend before starting Uvicorn. Serve the entire app through FastAPI, since static hosting alone lacks the prediction API. For an internet-facing service, configure authentication, HTTPS and upload limits before accepting submissions. Keep clinical data out of the demo.

## Original experiment

The custom CNN scored 32/39 (82.05%) and MobileNetV2 scored 35/39 (89.74%) on the original Colab image split. Patient independence was not verified. Scores are uncalibrated. The heatmap reflects the predicted class and can highlight background regions.
