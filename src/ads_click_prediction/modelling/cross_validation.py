from sklearn.model_selection import cross_val_score,StratifiedKFold
from sklearn.pipeline import Pipeline
def cross_val_model(model,X,y,split_size):
    stra_kfold = StratifiedKFold(n_splits=split_size,shuffle=True,random_state=42)
    cross_scores = cross_val_score(model,X,y,scoring="f1_macro",cv=stra_kfold)
    result = {
        "f1_mean":cross_scores.mean(),
        "f1_std":cross_scores.std()
    }
    return result