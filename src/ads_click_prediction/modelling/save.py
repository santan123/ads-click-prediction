import os
import joblib
def save_trained_model(pipeline,save_path="models/trained/model.pkl"):
    os.makedirs(os.path.dirname(save_path),exist_ok=True)
    joblib.dump(pipeline,save_path)
    return save_path

