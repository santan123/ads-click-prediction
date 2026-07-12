import os
import pandas as pd
from ads_click_prediction.data.loader import read_csv
def test_loader(tmp_path):
    df = pd.DataFrame({
        "id":[1,2,3,4,5,6,7,8,9,10],
        "full_name":["User1","User2","User3","User4","User5","User6","User7","User8","User9","User10"],
        "age":[10,20,30,40,50,60,31,53,65,23],
        "gender":["Male","Female","Male","Non-Binary","Female","Male","Male","Non-Binary","Female","Female"],
        "device":["Desktop","Mobile","Tablet","Desktop","Mobile","Desktop","Tablet","Mobile","Mobile","Desktop"],
        "ad_position":["Top","Bottom","Side","Top","Bottom","Top","Bottom","Side","Top","Bottom"],
        "browsing_history":["Entertainment","News","Education","Entertainment","News","Entertainment","News","Education","News","Entertainment"],
        "time_of_day":["Morning","Afternoon","Night","Morning","Night","Morning","Morning","Night","Afternoon","Night"],
        "click":[1,0,1,0,1,1,0,1,1,1]
    })
    os.makedirs(tmp_path/"data/raw",exist_ok=True)
    df.to_csv(tmp_path/"data/raw/ad_click_dataset.csv",index=False)
    ad_click_df = read_csv(tmp_path/"data/raw")

    assert isinstance(ad_click_df,pd.DataFrame)
    assert "id" in ad_click_df
    assert "age" in ad_click_df
    assert "gender" in ad_click_df
    assert "device" in ad_click_df
    assert "ad_position" in ad_click_df
    assert "browsing_history" in ad_click_df
    assert "time_of_day" in ad_click_df
    assert "click" in ad_click_df
    