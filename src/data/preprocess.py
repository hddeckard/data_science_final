import os
import pandas as pd
from .load_in import load_dataset


def preprocessing():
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

    
    numbers = ['Age', 'Usage Frequency', 'Support Calls', 'Last Interaction', 'Total Spend']
    obs = ['Gender', 'Contract Length', 'Subscription Type']

    num_transform = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), 
                                ('scaler', StandardScaler())])

    obs_transform = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')),
                                ('encoder', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(
        transformers = [
            ("num", num_transform, numbers),
            ("cat", obs_transform, obs)
    ]
)



if __name__ == "__main__":
    # Load the raw dataset
    raw = load_dataset("data/raw/train.csv")
    # Clean the dataset
    cleaned = clean_dataset(raw)
    # Ensure the processed directory exists
    os.makedirs("data/clean", exist_ok=True)
    # Save the cleaned data
    processed_path = "data/clean/clean_train.csv"
    cleaned.to_csv(processed_path, index=False)
    print(f"Cleaned data saved to {processed_path}")
