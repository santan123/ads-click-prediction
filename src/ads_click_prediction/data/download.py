import os
import kagglehub
import shutil

def download_and_save_data(dataset_name,target_dir="data/raw"):
    path = kagglehub.dataset_download(dataset_name)
    os.makedirs(target_dir,exist_ok=True)
    file_name = os.listdir(path)[0]
    full_path = os.path.join(path,file_name)
    shutil.copy(full_path,target_dir)
    return target_dir