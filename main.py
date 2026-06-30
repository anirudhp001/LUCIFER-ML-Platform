from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np

app = FastAPI(title="LUCIFER Inference API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load artifacts
try:
    pca_mu = np.load("lucifer_pca_mean.npy")
    pca_sc = np.load("lucifer_pca_scale.npy")
    pca_V = np.load("lucifer_pca_components.npy")
    # For k=2
    pca_V_k = pca_V[:2, :]
except FileNotFoundError:
    print("Warning: Model artifacts not found. Run train_dummy_model.py first.")
    pca_mu = np.zeros(6)
    pca_sc = np.ones(6)
    pca_V_k = np.zeros((2, 6))

class SensorInput(BaseModel):
    features: list[float]  # 6D values

class InferenceOutput(BaseModel):
    pca_linear: list[float]
    method: str

@app.post("/infer", response_model=InferenceOutput)
async def infer(body: SensorInput):
    x = np.array(body.features, dtype=np.float32)
    # Standard scale
    x_s = (x - pca_mu) / pca_sc
    
    # Linear PCA path (k=2)
    pca_z = x_s @ pca_V_k.T
    
    return {
        "pca_linear": pca_z.tolist(),
        "method": "LUCIFER-v3-API"
    }

@app.get("/health")
async def health():
    return {"status": "ok", "model": "LUCIFER-v3", "dataset": "gesture"}
