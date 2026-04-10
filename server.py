"""
Kinetic Vision — FastAPI Backend Server
========================================
Serves the frontend and provides WebSocket-based
real-time sign language classification using SigLIP model.
"""

import asyncio
import base64
import io
import json
import time
import os
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification
import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None

# ─── Configuration ────────────────────────────────────────────────────
# Looks for 'asl_model' in the current directory (for cloud), falls back to D drive if missing
LOCAL_WINDOWS_PATH = r"D:\New folder (5)\asl_model"
ASL_MODEL_PATH = "asl_model" if os.path.exists("asl_model") else LOCAL_WINDOWS_PATH

LOCAL_ISL_PATH = r"d:\kinetic_vision\isl_model\kinetic_vision_v1.h5"
ISL_MODEL_PATH = "isl_model/kinetic_vision_v1.h5" if os.path.exists("isl_model/kinetic_vision_v1.h5") else LOCAL_ISL_PATH

STATIC_DIR = Path(__file__).parent / "static"

# ─── Global Model References ─────────────────────────────────────────
asl_model = None
asl_processor = None
device = None
isl_model = None
isl_labels = {str(i): chr(65+i) for i in range(26)} # Fallback labels A-Z


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML models on startup, cleanup on shutdown."""
    global asl_model, asl_processor, device, isl_model

    print("=" * 60)
    print("  KINETIC VISION — Starting Up")
    print("=" * 60)

    # Select device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("  Using CPU (no GPU detected)")

    # Load ASL model
    print(f"\n  Loading ASL model from: {ASL_MODEL_PATH}")
    start = time.time()
    asl_processor = AutoImageProcessor.from_pretrained(ASL_MODEL_PATH)
    asl_model = SiglipForImageClassification.from_pretrained(ASL_MODEL_PATH).to(device)
    asl_model.eval()
    elapsed = time.time() - start
    print(f"  ASL model loaded in {elapsed:.1f}s")
    print(f"  Classes: {list(asl_model.config.id2label.values())}")

    # Load ISL model
    if tf is not None:
        print(f"\n  Loading ISL model from: {ISL_MODEL_PATH}")
        isl_start = time.time()
        try:
            isl_model = tf.keras.models.load_model(ISL_MODEL_PATH, compile=False)
            isl_elapsed = time.time() - isl_start
            print(f"  ISL model loaded in {isl_elapsed:.1f}s")
        except Exception as e:
            print(f"  Failed to load ISL model: {e}")
    else:
        print("\n  TensorFlow not found. ISL model will not be loaded.")
    print("=" * 60)
    print("  Server ready at http://localhost:8000")
    print("=" * 60)

    yield

    print("\n  Shutting down Kinetic Vision...")


# ─── FastAPI App ──────────────────────────────────────────────────────
app = FastAPI(
    title="Kinetic Vision",
    description="Real-time Sign Language Translation",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── API Endpoints ───────────────────────────────────────────────────
@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "asl_model_loaded": asl_model is not None,
        "device": str(device),
    }


@app.get("/api/model-info")
async def model_info():
    """Return model metadata."""
    return {
        "asl": {
            "loaded": asl_model is not None,
            "classes": list(asl_model.config.id2label.values()) if asl_model else [],
            "num_classes": len(asl_model.config.id2label) if asl_model else 0,
        },
        "isl": {
            "loaded": isl_model is not None,
            "classes": list(isl_labels.values()) if isl_model else [],
            "num_classes": len(isl_labels) if isl_model else 0,
            "note": "Ready" if isl_model else "TensorFlow or ISL model not loaded",
        },
    }


def process_frame(frame_b64: str, language: str) -> dict:
    """Process a single frame through the appropriate model."""
    if language == "ISL":
        if isl_model is None:
            return {
                "prediction": "",
                "confidence": 0,
                "top5": {},
                "processing_time_ms": 0,
                "error": "ISL model is not loaded. Ensure TensorFlow and the .h5 file are present.",
            }

        start_time = time.time()

        # Decode base64 frame
        frame_bytes = base64.b64decode(frame_b64)
        image = Image.open(io.BytesIO(frame_bytes)).convert("RGB")

        # Dynamically determine image size from model input
        try:
            input_shape = isl_model.input_shape[1:3]
            target_size = input_shape if input_shape[0] is not None else (224, 224)
        except Exception:
            target_size = (224, 224)

        image = image.resize(target_size)
        img_array = np.array(image) / 255.0  # standard normalization
        img_array = np.expand_dims(img_array, axis=0)  # batch dim

        pred = isl_model.predict(img_array, verbose=0)[0]
        pred_idx = int(np.argmax(pred))
        confidence = float(pred[pred_idx])

        pred_letter = isl_labels.get(str(pred_idx), f"Class {pred_idx}")

        # Top 5
        top5_indices = np.argsort(pred)[-5:][::-1]
        top5 = {isl_labels.get(str(idx), f"Class {idx}"): float(pred[idx]) for idx in top5_indices}

        processing_time = (time.time() - start_time) * 1000

        return {
            "prediction": pred_letter,
            "confidence": round(confidence, 4),
            "top5": top5,
            "processing_time_ms": round(processing_time, 1),
        }

    if asl_model is None:
        return {
            "prediction": "",
            "confidence": 0,
            "top5": {},
            "processing_time_ms": 0,
            "error": "ASL model is still loading. Please wait...",
        }

    start_time = time.time()

    # Decode base64 frame
    frame_bytes = base64.b64decode(frame_b64)
    image = Image.open(io.BytesIO(frame_bytes)).convert("RGB")

    # Process through model
    inputs = asl_processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = asl_model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze()

    # Get prediction
    pred_idx = torch.argmax(probs).item()
    confidence = probs[pred_idx].item()
    
    label_dict = asl_model.config.id2label
    pred_letter = label_dict.get(pred_idx) or label_dict.get(str(pred_idx)) or f"Class {pred_idx}"

    # Top 5 predictions
    top5_values, top5_indices = torch.topk(probs, 5)
    top5 = {}
    for i, idx in enumerate(top5_indices.tolist()):
        label = label_dict.get(idx) or label_dict.get(str(idx)) or f"Class {idx}"
        top5[label] = round(top5_values[i].item(), 4)

    processing_time = (time.time() - start_time) * 1000

    return {
        "prediction": pred_letter,
        "confidence": round(confidence, 4),
        "top5": top5,
        "processing_time_ms": round(processing_time, 1),
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time frame processing."""
    await websocket.accept()
    print("  Client connected via WebSocket")

    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)

            frame_b64 = message.get("frame", "")
            language = message.get("language", "ASL")

            try:
                # Run inference synchronously to prevent PyTorch OpenMP deadlocks
                result = process_frame(frame_b64, language)
                await websocket.send_json(result)
            except Exception as inner_e:
                print(f"  process_frame error: {inner_e}")
                traceback.print_exc()
                await websocket.send_json({"error": str(inner_e)})

    except WebSocketDisconnect:
        print("  Client disconnected")
    except Exception as e:
        print(f"  WebSocket error: {e}")
        traceback.print_exc()
        try:
            await websocket.close()
        except:
            pass


# ─── Static Files (Frontend) ─────────────────────────────────────────
# Serve all static files, resolving index.html automatically
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


# ─── Entry Point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
