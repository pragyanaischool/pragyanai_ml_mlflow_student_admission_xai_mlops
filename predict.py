import os
import tempfile
from functools import lru_cache
import joblib
import pandas as pd
from config import FEATURES, get_storage_config
from storage import download_file, object_exists

@lru_cache(maxsize=2)
def load_model(model_key=None):
    cfg = get_storage_config()
    key = model_key or cfg["model_key"]
    if not object_exists(key):
        raise FileNotFoundError(f"Model '{key}' not found. Run train.py first.")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.joblib")
        download_file(key, path)
        return joblib.load(path)

def prepare_features(values, feature_names=None):
    names = feature_names or FEATURES
    missing = [f for f in names if f not in values]
    if missing: raise ValueError(f"Missing features: {missing}")
    x = pd.DataFrame([{f: values[f] for f in names}])
    for col in names: x[col] = pd.to_numeric(x[col], errors="raise")
    if x.isna().any().any(): raise ValueError("Input contains missing values.")
    return x

def predict_admission(values, model=None):
    model = model or load_model()
    x = prepare_features(values)
    prediction = int(model.predict(x)[0])
    probability = float(model.predict_proba(x)[0, 1]) if hasattr(model, "predict_proba") else float(prediction)
    return {"prediction":prediction,"probability":probability,
        "label":"Likely to be Admitted" if prediction else "Unlikely to be Admitted",
        "features":x.iloc[0].to_dict()}
