import pandas as pd
# Bringing in both necessary datasets

def load_dataset():
    """Load the customer churn dataset."""
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    
    return train, test
