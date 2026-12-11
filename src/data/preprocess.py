import os
import pandas as pd
from .load_in import load_dataset
import numpy as np

# Filling in missing data to make the dataframes usable and creating X and y
def preprocessing(train, test):
    train['Last Interaction'] = train["Last Interaction"].fillna(0)
    train['Support Calls'] = train['Support Calls'].replace(
    ['NaN', 'none', 'nan', ''], np.nan
    ).fillna(0)
    train['Payment Delay'] = train['Payment Delay'].fillna(0)
    train['Tenure'] = train['Tenure'].fillna(0)


    test['Last Interaction'] = test["Last Interaction"].fillna(0)
    test['Support Calls'] = test['Support Calls'].replace(
    ['NaN', 'none', 'nan', ''], np.nan
    ).fillna(0)
    test['Payment Delay'] = test['Payment Delay'].fillna(0)
    test['Tenure'] = test['Tenure'].fillna(0)


    X = train.drop(columns=['Churn', 'CustomerID', 'Last Due Date', 'Last Payment Date', 'Payment Delay', 'Customer Status'])
    y = train['Churn']

    return X, y     




