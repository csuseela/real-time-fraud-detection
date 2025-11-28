import pandas as pd
from sklearn.preprocessing import StandardScaler

def prepare_features(df: pd.DataFrame):
    """
    Prepare features and label.
    - Standardize Amount and Time
    - Return X, y, and scalers dictionary
    """
    df = df.copy()

    scaler_amount = StandardScaler()
    scaler_time = StandardScaler()

    df["scaled_amount"] = scaler_amount.fit_transform(df[["Amount"]])
    df["scaled_time"] = scaler_time.fit_transform(df[["Time"]])

    df = df.drop(columns=["Amount", "Time"])

    X = df.drop(columns=["Class"])
    y = df["Class"]

    scalers = {"amount": scaler_amount, "time": scaler_time}
    return X, y, scalers

if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    X, y, scalers = prepare_features(df)
    print(X.shape, y.shape)
