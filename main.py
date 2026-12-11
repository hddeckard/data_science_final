from src.data.load_in import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier, plot_tree
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from src.data.preprocess import preprocessing
from src.features.create_features import build_features
from src.models.train_model import make_tree
from src.models.evaluate_model import evaluate



def main():
    train, test = load_dataset()

    X, y = preprocessing(train, test)

    preprocessor = build_features()
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=123)
    print("Training:", X_train.shape)
    print("Testing:", X_test.shape)

    model = make_tree(X_train, y_train, preprocessor)

    auc, val_predictions = evaluate(model, X_test, y_test)

    print("AUC: ", auc)

if __name__ == "__main__":
    main()
#hi