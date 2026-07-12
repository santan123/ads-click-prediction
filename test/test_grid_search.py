import pandas as pd
from ads_click_prediction.data.preprocessing import split_feature_target,scale_features
from ads_click_prediction.modelling.grid_search import grid_search
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
def test_grid_search():
    model = SVC(kernel="rbf",C=1,class_weight="balanced")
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
    X,y = split_feature_target(df,features,target)
    num_features = ["age"]
    cat_features = ["gender","device","ad_position","browsing_history","time_of_day"]
    col_transformer = scale_features(num_features,cat_features)
    X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    svc_col = Pipeline([
        ("col_transformer",col_transformer),
        ("model",model)
    ])
    params_grid = {
        "model__C":[0.01,0.1,1,10]
    }
    # Grid search
    best_estimator = grid_search(svc_col,params_grid,X_train,y_train,split_size=3)

    assert isinstance(best_estimator,Pipeline)
