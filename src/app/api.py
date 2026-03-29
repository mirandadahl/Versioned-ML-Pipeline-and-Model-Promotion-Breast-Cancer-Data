# src/app/api.py
import json
import joblib
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Feature List request schema for for Breast Cancer dataset
class BreastCancerRequest(BaseModel):
    features: list[float]

def create_app(
    model_path: str = "models/breast_cancer_model.pkl",
    metadata_path: str = "models/metadata.json",
):
    """
    Creates a FastAPI app that serves predictions for Breast Cancer model.
    """
    # Helpful guard so students get a clear error if they forgot to train first
    if not Path(model_path).exists():
        raise RuntimeError(
            f"Model file not found at '{model_path}'. "
            "Train the model first (run the DAG or scripts/train_model.py)."
        )

    model = joblib.load(model_path)

    # Load metadata for /model/info
    metadata = None
    if Path(metadata_path).exists():
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

    app = FastAPI(title="Breast Cancer Model API")

    # Map numeric predictions to class names
    target_names = {0: "malignant", 1: "benign"}

    @app.get("/")
    def root():
        return {
            "message": "Breast Cancer model is ready for inference!",
            "classes": target_names,
        }

    @app.get("/model/info")
    def model_info():
        """Return metadata for the currently loaded model."""
        if metadata is None:
            raise HTTPException(
                status_code=503,
                detail="No model metadata available.",
            )
        return metadata

    @app.post("/predict")
    def predict(request: BreastCancerRequest):
        X = np.array([request.features])
        try:
            idx = int(model.predict(X)[0])
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"prediction": target_names[idx], "class_index": idx}

    # return the FastAPI app
    return app