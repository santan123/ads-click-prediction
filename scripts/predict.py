import pandas as pd
from ads_click_prediction.modelling.load import load_data
from ads_click_prediction.utils.config import config

# Load config
config = config()
# Model path
model_path = config["paths"]["model_path"]

if __name__ == "__main__":
    age = int(input("Enter your age:"))
    gender = str(input("Enter your gender:"))
    device_type = str(input("Enter device type:"))
    ad_position = str(input("Enter ads position:"))
    browsing_history = str(input("Enter browsing history:"))
    time_of_day = str(input("Enter time of the day:"))
    model= load_data(model_path)
    X = pd.DataFrame({
        "age":[age],
        "gender":[gender],
        "device_type":[device_type],
        "ad_position":[ad_position],
        "browsing_history":[browsing_history],
        "time_of_day":[time_of_day]
    })
    y_predict = model.predict(X)
    if (y_predict[0] == 1):
        print("THE USER CLICKED ON THE ADS")
    else:
        print("THE USER DID NOT CLICK ON THE ADS")

