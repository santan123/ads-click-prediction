import os
import kagglehub
import shutil

def download_and_save_data(dataset_name):
    path = kagglehub.dataset_download(dataset_name)
    file_name = os.listdir(path)[0]
    full_path = os.path.join(path,file_name)
    target_dir = "data/raw"
    shutil.copy(full_path,target_dir)
