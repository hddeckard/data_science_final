
if __name__ == "__main__":
    cleaned_path = "data/processed/clean_train.csv"
    df = load_dataset(cleaned_path)

    X = df.drop(columns=['Churn', 'CustomerID', 'Last Due Date', 'Last Payment Date', 'Payment Delay', 'Customer Status'])
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=123)

    os.makedirs("data/processed", exist_ok=True)
    train.to_csv("data/processed/card_transdata_train.csv", index=False)
    val.to_csv("data/processed/card_transdata_validation.csv", index=False)
    test.to_csv("data/processed/card_transdata_test.csv", index=False)

    print("Train, validation, and test sets have been saved to data/processed/")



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

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=123)
print("Training:", X_train.shape)
print("Testing:", X_test.shape)
