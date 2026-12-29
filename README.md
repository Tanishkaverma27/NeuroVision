# NeuroVision

A React, Tailwind and Vite interface for the binary MobileNetV2 brain MRI classifier trained in Colab. Use de-identified teaching examples only. The model cannot verify the image type, detect out-of-distribution inputs or establish a diagnosis. The historical benchmark uses 39 test images with no confirmed patient-level separation.

## Browser inference on Windows

Open this folder in VS Code with Node 22.12+ installed. In PowerShell run

    npm.cmd ci
    npm.cmd run dev

Open the local URL Vite prints. Select Load model and choose your trusted best_mobilenet.keras. Choose a JPG or PNG and select Analyze scan. Model and image are held in memory. Print / PDF uses the browser's print dialog. Refreshing clears session history. The model and dataset are excluded from this archive. If needed, recover the model in the original Colab runtime with

    from google.colab import files
    files.download('best_mobilenet.keras')

The browser reader targets the Keras 3 Sequential checkpoint from this project. It expects inference-inactive augmentation, rescaling to [-1,1], a standard 224x224 MobileNetV2 without the ImageNet top, global average pooling, 128 ReLU units, dropout and one sigmoid output. TensorFlow.js reads the HDF5 tensors through h5wasm. Scores over 0.5 map to yes. Grad-CAM uses the predicted class logit at the final convolutional feature maps. Always check numerical agreement against Colab with the same exported RGB image. Decoder and resizing differences can affect borderline scores.

## Optional local FastAPI mode

Make a backend/models folder and place your trusted best_mobilenet.keras there. Use Python 3.11 or 3.12 and the TensorFlow version from your training runtime if necessary. In the project root run

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
    .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

Open another PowerShell terminal in the same folder, stop any earlier Vite instance and run

    $env:VITE_INFERENCE="api"
    npm.cmd run dev

Vite forwards /api/predict to FastAPI on localhost. This mode sends the selected image to that server. Do not expose the development server publicly. The private hosted site uses browser inference only.
