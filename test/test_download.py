import os
from ads_click_prediction.data.download import download_and_save_data

def test_download(tmp_path):
    dataset_name = "marius2303/ad-click-prediction-dataset"
    target_dir = tmp_path/"data/raw"
    path = download_and_save_data(dataset_name,target_dir)
    assert str(path) == str(target_dir)
    assert os.path.exists(path)