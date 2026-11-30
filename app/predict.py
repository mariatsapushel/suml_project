from pathlib import Path

import joblib
from sklearn.datasets import load_iris

MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"

model = joblib.load(MODEL_PATH)
class_names = load_iris().target_names


def predict(features):
    label = model.predict([features])[0]
    return class_names[label]