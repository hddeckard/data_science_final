import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def check_metrics(data):
    
    train_accuracy = metrics.accuracy_score(y_train, y_pred_train)
    train_f1 = metrics.f1_score(y_train, y_pred_train)

    print(train_accuracy, train_f1)


if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset
    from src.models.train_model import train_models

    data = load_dataset("data/train.csv")
    
    
