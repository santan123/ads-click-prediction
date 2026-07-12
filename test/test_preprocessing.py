from ads_click_prediction.data.preprocessing import split_feature_target,scale_features
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
import pandas as pd
def test_preprocessing():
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
    features = ["age","gender","device","ad_position","browsing_history","time_of_day"]
    target = "click"
    
    #Using the split feature target function
    X,y = split_feature_target(df,features,target)

    # Scale X_train and X_val
    num_features = ["age"]
    cat_features = ["gender","device","ad_position","browsing_history","time_of_day"]
    col_transformer = scale_features(num_features,cat_features)
    
    # Train-test split
    X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    X_train_scaled = col_transformer.fit_transform(X_train)
    X_val_scaled = col_transformer.transform(X_val)
    

    assert X.shape[0] == y.shape[0]
    assert isinstance(col_transformer,ColumnTransformer)
    assert X_train_scaled.shape[0] == X_train.shape[0]
    assert X_val_scaled.shape[0] == X_val.shape[0]
    assert X_train_scaled.shape[1] > X_train.shape[1]
    assert X_val_scaled.shape[1] > X_val.shape[1]