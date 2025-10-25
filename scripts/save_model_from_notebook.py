"""
Helper to save model and maps from inside your notebook environment.
Use it by importing `model`, `user_map`, `item_map`, and `user_items` from notebook then run:
    python scripts/save_model_from_notebook.py
This file expects you export these objects as picklable variables in a temporary script or interactive session.
"""
import joblib, json, os
from pathlib import Path
import numpy as np

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "model" / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

def save_from_objects(model_obj, user_map: dict, item_map: dict, user_items_csr=None):
    joblib.dump(model_obj, ARTIFACT_DIR / "model.pkl")
    with open(ARTIFACT_DIR / "user_map.json", "w") as f:
        json.dump(user_map, f)
    with open(ARTIFACT_DIR / "item_map.json", "w") as f:
        json.dump(item_map, f)
    if user_items_csr is not None:
        np.savez_compressed(ARTIFACT_DIR / "user_items.npz",
                            data=user_items_csr.data,
                            indices=user_items_csr.indices,
                            indptr=user_items_csr.indptr,
                            shape=user_items_csr.shape)

if __name__ == "__main__":
    print("This helper requires you call save_from_objects(...) from your notebook context with model and maps.")
