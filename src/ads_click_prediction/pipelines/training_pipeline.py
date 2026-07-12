from ads_click_prediction.utils.config import config
from ads_click_prediction.data.download import download_and_save_data
from ads_click_prediction.data.loader import read_csv
from ads_click_prediction.data.preprocessing import split_feature_target,scale_features
from ads_click_prediction.modelling.cross_validation import cross_val_model
from ads_click_prediction.modelling.train import train_model
from ads_click_prediction.modelling.save import save_trained_model
from ads_click_prediction.modelling.evaluate import evaluate_model
from ads_click_prediction.modelling.grid_search import grid_search
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Get model
def get_model(model_type):
    if model_type == "SVC":
        return SVC(kernel="rbf",C=1,)
  
  
# Load config
config = config()

def run_training_pipeline():

    data_path = config["data"]["path"]
    data_target = config["data"]["target"]
    data_features = config["data"]["features"]
    data_numeric_features = config["data"]["numeric"]
    data_categorical_features = config["data"]["categorical"]
    data_test_size = config["data"]["test_size"]
    data_random_state = config["data"]["random_state"]
    model_type = config["model"]["type"]
    model = get_model(model_type)
    training_cv_folds = config["training"]["cv_folds"]
    paths_model_path = config["paths"]["model_path"]

    # Download data and save it
    path_data = download_and_save_data("marius2303/ad-click-prediction-dataset",data_path)

    # Read CSV
    df = read_csv(data_path)

    # Split feature and target
    X,y = split_feature_target(df,data_features,data_target)

    # Scale features
    col_transformer = scale_features(data_numeric_features,data_categorical_features)

    # column transformer-decision tree pipeline
    col_tree_pipeline = Pipeline([
        ("col_transform",col_transformer),
        ("model",model)
    ])
    
    # Train-test split
    X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=data_test_size,random_state=data_random_state,stratify=y)

    # Param grid
    params_grid = {
        "model__C": [0.01,0.1,1,10]
    }
    # Grid search 
    best_estimator = grid_search(col_tree_pipeline,params_grid,X_train,y_train,split_size=5)

    # Cross validation
    result = cross_val_model(best_estimator,X_train,y_train,split_size=training_cv_folds)

    # Scale the X_train before using it 
    model = train_model(best_estimator,X_train,y_train)

    # Save trained model
    save_path = save_trained_model(best_estimator,save_path=paths_model_path)

    # Evaluate model
    score_f1 = evaluate_model(best_estimator,X_val,y_val)

    return result,score_f1

    

