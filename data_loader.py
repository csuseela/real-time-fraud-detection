import pandas as pd

def load_data(path: str = "data/creditcard.csv") -> pd.DataFrame:
    """Load the Kaggle credit card fraud dataset."""
    return pd.read_csv(path)

if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df["Class"].value_counts(normalize=True))
