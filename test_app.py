"""Minimal test FastAPI app for HF Spaces deployment verification."""
import os
from fastapi import FastAPI

app = FastAPI(title="Test App")

@app.get("/")
def root():
    return {"status": "ok", "test": "hello-world"}

@app.get("/health")
def health():
    return {"ok": True}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("test_app:app", host="0.0.0.0", port=int(os.getenv("PORT", "7860")), log_level="debug")
