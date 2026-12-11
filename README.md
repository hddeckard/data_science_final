# Customer Churn Predictions

This repository has been made for the purpose of the Intro to Data Science final project. It includes a classifier to identify whether or not a customer will churn. 

# Purpose 

This project was used to combine the topics we have learned throughout the entirety of MAT 311 to create a classifier that performs at a high level. 

# Layout
├── main.py                 # Entry point that runs the entire thing
├── requirements.txt        # Python dependencies
├── data/
│   ├── test.csv
│   └── train.csv
├── notebooks/
│   └── decision_tree_final.ipynb # project notebook
└── src/
    ├── data/ # all data processing related files
    │   ├── load_in.py
    │   └── preprocess.py
    ├── features/
    │   └── create_features.py
    ├── models/ # my three models
    │   ├── evaluate_model.py
    │   └── train_model.py
    └── visualization/ # all visualization files
        └── eda.py

# Running the example
Install the dependencies and run the pipeline. You should use the versions of the dependencies as specified by the requirements file:

conda create -n churn_pred --file requirements.txt
conda activate churn_pred
python main.py
