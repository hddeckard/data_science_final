from sklearn.metrics import roc_auc_score

def evaluate(model, X_test, y_test):
  val_predictions = model.predict_proba(X_test)[:,1]

  auc = roc_auc_score(y_test, val_predictions)

  return val_predictions, auc


  
