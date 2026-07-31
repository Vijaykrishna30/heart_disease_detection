# Cardiomegaly (Heart) X-ray Detection

One-line summary: A simple FastAPI + HTML frontend demo that screens chest X-rays for cardiomegaly using a pre-trained TensorFlow model (educational / research use only — not for clinical diagnosis).

---

## Table of contents
- [What this is](#what-this-is)
- [Stack](#stack)
- [Project structure](#project-structure)
- [How it fits together](#how-it-fits-together)
- [Requirements](#requirements)
- [Quickstart — run locally](#quickstart---run-locally)
- [API](#api)
- [Frontend usage](#frontend-usage)
- [Model details](#model-details)
- [Notes & recommendations](#notes--recommendations)
- [Contributing](#contributing)
- [License & disclaimer](#license--disclaimer)

## What this is
A small prototype for screening chest X-ray images to detect cardiomegaly (enlarged heart) using a Keras/TensorFlow model. It exposes a FastAPI backend that accepts an X-ray image and returns a probability, prediction label, and other metadata; a minimal HTML frontend demonstrates uploading an image and viewing results.

### Stack
- Language(s): Python (backend), HTML/JS (frontend)
- Framework / runtime: FastAPI (backend), vanilla HTML+JS frontend (Chart.js for visualization)
- Notable libraries: TensorFlow / Keras, FastAPI, Uvicorn, Pillow, OpenCV (used in code), NumPy

## Project structure
Top-level important entries:
```
.vscode/                      IDE settings (editor-specific)
backend/
  app.py                      FastAPI application and prediction logic
  heart_xray_cardiomegaly_81acc.h5   Pre-trained Keras model (binary classifier)
  model_metadata.json         Model metadata (threshold, validation accuracy)
  requirements.txt            Python dependencies for backend
frontend/
  index.html                  Single-file frontend UI (uploads image, shows result)
```

How it fits together:
- The frontend (frontend/index.html) uploads an X-ray image via multipart POST to the backend `/predict` endpoint.
- The backend (backend/app.py) preprocesses the image (resize to 224x224, normalize), constructs a placeholder clinical feature vector, and calls the loaded Keras model to get a probability.
- A threshold (from model_metadata.json) is used to produce a label ("Cardiomegaly Detected" vs "Normal") and the backend returns probability, model accuracy, and suggested causes.

## Requirements
- Python 3.8+ recommended
- The backend dependencies are listed in `backend/requirements.txt`. Key packages:
  - fastapi
  - uvicorn
  - tensorflow
  - opencv-python
  - numpy
  - python-multipart
  - pillow

Note: TensorFlow version matters — test with a 2.x release compatible with the saved model. If you run into issues loading the `.h5` file, try matching the TF version used when the model was created (or export to a SavedModel format).

## Quickstart — run locally

1. Clone the repo
   ```bash
   git clone https://github.com/Vijaykrishna30/heart_disease_detection.git
   cd heart_disease_detection
   ```

2. Create and activate a virtual environment (optional but recommended)
   ```bash
   python -m venv .venv
   source .venv/bin/activate    # macOS / Linux
   .venv\Scripts\activate       # Windows (PowerShell/CMD)
   ```

3. Install backend dependencies
   ```bash
   pip install -r backend/requirements.txt
   ```

4. Start the API server
   ```bash
   # From the repository root
   uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
   ```

5. Open the frontend
   - Open `frontend/index.html` in a browser (double-click or serve it with a static server).
   - The frontend expects the backend at `http://localhost:8000/predict` by default.

## API

- GET /
  - Returns a small health message.
  - Example: `http://localhost:8000/`

- POST /predict
  - Content type: multipart/form-data
  - Form field: `file` — the chest X-ray image (any common image format)
  - Example curl:
    ```bash
    curl -X POST -F "file=@/path/to/xray.jpg" http://localhost:8000/predict
    ```
  - Response (JSON):
    ```json
    {
      "prediction": "Cardiomegaly Detected",
      "probability": 0.732,
      "threshold": 0.46,
      "model_accuracy": "81.06%",
      "possible_causes": [...],
      "note": "This is a screening result. Clinical confirmation is required."
    }
    ```

Notes on inputs:
- The backend resizes input images to 224x224 and normalizes pixel values to [0,1].
- The current implementation sends a placeholder clinical data vector to the model: `clinical_data = np.array([[0.5, 0]])`. Replace with real normalized clinical data if your model expects it.

## Frontend usage
- The frontend is a single-file app at `frontend/index.html`. It:
  - Lets the user upload an X-ray image.
  - Sends the image to `http://localhost:8000/predict`.
  - Displays the prediction, confidence (as a bar chart via Chart.js), and allows downloading a simple text report.

If you host the frontend from a different origin, backend CORS is already configured to allow all origins in `app.add_middleware(CORSMiddleware, allow_origins=["*"], ...)`.

## Model details
- Model file: `backend/heart_xray_cardiomegaly_81acc.h5`
- Metadata: `backend/model_metadata.json`
  - best_threshold: 0.46
  - validation_accuracy: 0.8106 (≈81.06%)
- Input image size used in code: 224x224
- The model in `app.py` is loaded with `compile=False` (for inference).
- The model appears to accept two inputs: an image tensor and a clinical features array (the code calls `model.predict([image, clinical_data])`).

## Notes & recommendations
- The repository is a prototype/demonstration. Do NOT use it for clinical decision-making.
- Pin TensorFlow to a compatible version in `requirements.txt` (e.g., `tensorflow==2.11.0`) if you encounter model-loading issues.
- Large model file: store models outside source control for production (use a model registry, cloud storage, or release assets) to avoid bloating git history.
- Consider:
  - Exporting the model as SavedModel and serving it with TensorFlow Serving or a lightweight API wrapper for production.
  - Adding input validation and stronger error handling in `app.py`.
  - Adding environment variables (e.g., host, port, model path, allowed origins) rather than hardcoding strings.
  - Adding unit tests for predict/preprocess functions and integration tests for the API.
  - Containerizing with Docker to make reproducible deployments.

## Contributing
- To suggest improvements: open issues or submit pull requests.
- Helpful contributions: version pinning, tests, Dockerfile, CI workflow, improved model handling, and real clinical data handling with appropriate privacy measures.

## Troubleshooting
- Model fails to load: check TensorFlow version compatibility and ensure the `.h5` file is present at `backend/heart_xray_cardiomegaly_81acc.h5`.
- High memory usage: switch to a smaller model or use GPU-aware serving; consider batching and using TensorFlow Serving.
- CORS errors: backend currently allows all origins; tighten `allow_origins` for production.

## License & disclaimer
- Add your preferred license (e.g., MIT) to the repository root if you want to allow reuse.
- Disclaimer: This software is for educational/research purposes only and is not a medical device. Clinical decisions must be made by qualified professionals.

---

If you’d like, I can:
- create this README.md in the repository,
- add a Dockerfile for local reproducible runs,
- suggest specific TensorFlow version pins or a sample Dockerfile and GitHub Actions workflow for CI.
```
