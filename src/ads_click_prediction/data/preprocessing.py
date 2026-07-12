from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import pandas as pd
def split_feature_target(data,features,target):
    X = data[features]
    y = data[target]
    return X,y

def scale_features(num_features,cat_features):
   num_pipeline = Pipeline([
       ("sim_imp",SimpleImputer(strategy="mean")),
       ("std_scaler",StandardScaler())
   ])
   cat_pipeline = Pipeline([
       ("sim_imp",SimpleImputer(strategy="most_frequent")),
       ("enc",OneHotEncoder(handle_unknown="ignore"))
   ])

   col_transformer = ColumnTransformer(transformers=[
        ("num",num_pipeline,num_features),
        ("cat",cat_pipeline,cat_features)    
   ],remainder="passthrough"
   )

   return col_transformer
   
