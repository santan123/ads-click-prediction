import joblib
def load_data(save_path):
    model = joblib.load(save_path)
    return model