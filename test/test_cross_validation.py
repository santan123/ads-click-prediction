import pandas as pd
from ads_click_prediction.data.preprocessing import split_feature_target
from ads_click_prediction.modelling.cross_validation import cross_val_model
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import train_test_split
def test_cross_validation():
    # Model
    model = SVC(kernel="rbf",C=1,class_weight="balanced")
    # Dataframe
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
    # Split feature and target
    X,y = split_feature_target(df,features,target)

    # Num and cat features
    num_features = ["age"]
    cat_features = ["gender","device","ad_position","browsing_history","time_of_day"]

    # Pipelines
    cat_pipline = Pipeline([
        ("sim_imp",SimpleImputer(strategy="most_frequent")),
        ("enc",OneHotEncoder(handle_unknown="ignore"))
    ])
    num_pipeline = Pipeline([
        ("sim_imp",SimpleImputer(strategy="mean")),
        ("std_scaler",StandardScaler())
    ])
    
    # Column transformer
    col_transfrom = ColumnTransformer(transformers=[
        ("cat",cat_pipline,cat_features),
        ("num",num_pipeline,num_features)
    ],remainder="passthrough")

    # SVM pipeline
    svm_pipeline = Pipeline([
        ("col_transformer",col_transfrom),
        ("model",model)
    ])

    # Split
    X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

    # Cross validation
    result = cross_val_model(svm_pipeline,X_train,y_train,split_size=2)

    # Assertions
    assert isinstance(result,dict)
    assert "f1_mean" in result
    assert "f1_std" in result