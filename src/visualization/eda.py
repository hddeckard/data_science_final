import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def plot_eda(df):
    # Plotting Churn Distribution
    sns.countplot(x='Churn', data=df)
    plt.title('Churn Class Distribution')
    plt.show()



if __name__ == "__main__":
    from src.data.load_in import load_dataset

    df = load_dataset("data/train.csv")
    plot_eda(df)
