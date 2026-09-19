from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import time

app = FastAPI(title="LM Arena Backend API", description="API for managing LM Arena interactions")

# Configure CORS
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:5503",
    "http://127.0.0.1:5503",
    "*"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
app.mount("/static", StaticFiles(directory=frontend_path), name="static")

@app.get("/")
def read_root():
    dist_file = os.path.join(frontend_path, "dist", "index.html")
    if os.path.exists(dist_file):
        return FileResponse(dist_file)
    return FileResponse(os.path.join(frontend_path, "index.html"))


# ----------------- Models -----------------

class ChatRequest(BaseModel):
    prompt: str
    model_name: str = "default-model"

class ChatResponse(BaseModel):
    response: str
    inference_time_ms: float

# ---------------- Endpoints ----------------

@app.get("/api/health")
def health_check():
    """
    Simple endpoint to check if the backend is running.
    """
    return {"status": "healthy", "timestamp": time.time()}

@app.post("/api/chat", response_model=ChatResponse)
def mock_chat_endpoint(request: ChatRequest):
    """
    Mock endpoint to serve as a boilerplate for the Interactive Demo section.
    You will replace the time.sleep and dummy text with actual model inference logic.
    """
    start_time = time.time()
    
    # Simulate processing time (e.g. running inference)
    time.sleep(1.2)
    
    dummy_response = f"This is a simulated response to your prompt: '{request.prompt}'. Replace this logic with your real AI model implementation."
    
    end_time = time.time()
    inference_time = (end_time - start_time) * 1000
    
    return ChatResponse(
        response=dummy_response,
        inference_time_ms=inference_time
    )

if __name__ == "__main__":
    import uvicorn
    # This allows you to run `python main.py` directly for testing
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
