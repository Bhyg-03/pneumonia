from contextlib import asynccontextmanager
import io
import os
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from pipeline import PneumoAIPipeline

pipeline = PneumoAIPipeline()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    pipeline.load_models()
    yield


app = FastAPI(
    title="PneumoAI Clinical Diagnostic API",
    description="Integrated Restormer + EfficientFormerV2-S2 + Multi-Scale Grad-CAM + YOLOv11s inference backend",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")

if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def read_root():
    dist_file = os.path.join(FRONTEND_DIR, "dist", "index.html")
    if os.path.exists(dist_file):
        return FileResponse(dist_file)
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/api/health")
def health_check():
    """Reports backend status, compute device, and loaded pipeline checkpoints."""
    return {
        "status": "healthy" if pipeline.loaded else "initializing",
        "device": str(pipeline.device),
        "models_loaded": pipeline.loaded,
        "pipeline": {
            "restorer": pipeline.restorer_path.name,
            "classifier": pipeline.classifier_path.name,
            "detector": pipeline.detector_path.name,
            "classes": pipeline.class_names,
        },
        "timestamp": time.time(),
    }


@app.post("/api/predict")
async def predict_xray(
    file: UploadFile = File(...),
    use_restormer: bool = Form(True),
    yolo_conf: float = Form(0.15),
):
    """
    Runs the full diagnostic pipeline on an uploaded chest radiograph:
      1) Restormer denoising & enhancement
      2A) EfficientFormerV2-S2 (3-class TTA) + Multi-Scale Grad-CAM opacity heatmap
      2B) YOLOv11s lung opacity bounding box localization
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        # Allow missing/octet-stream content_type if PIL can open it, otherwise fail cleanly
        pass

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    clamped_conf = max(0.05, min(0.95, float(yolo_conf)))
    result = pipeline.predict(pil_img, use_restormer=use_restormer, yolo_conf=clamped_conf)
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
