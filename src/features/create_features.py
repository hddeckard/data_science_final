from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Transforming my data so I can create my models without errors
def build_features():
    # breaking out variables between ints and objects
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
    return preprocessor


    

