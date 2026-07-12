from sklearn.model_selection import GridSearchCV,StratifiedKFold

def grid_search(model,param_grid,X_train,y_train,split_size):
    skf = StratifiedKFold(n_splits=split_size,shuffle=True,random_state=42)
    grid_search = GridSearchCV(model,param_grid,scoring="f1_macro",n_jobs=1,cv=skf)
    grid_search.fit(X_train,y_train)
    return grid_search.best_estimator_