import pandas as pd
import os

def read_csv(data_path):
    file_name = os.listdir(data_path)[0]
    full_path = os.path.join(data_path,file_name)
    df = pd.read_csv(full_path)
    return df
