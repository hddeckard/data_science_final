import pandas as pd


def load_dataset():
    """Load the customer churn dataset."""
    train = read_csv('data/raw/train.csv')
    test = read_csv('data/raw/test.csv')
    
    return train, test
