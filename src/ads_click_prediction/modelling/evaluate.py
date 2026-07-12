from sklearn.metrics import f1_score,accuracy_score,precision_score
def evaluate_model(model,X_val,y_val):
    y_predict = model.predict(X_val)
    score_f1 = f1_score(y_val,y_predict)
    return score_f1