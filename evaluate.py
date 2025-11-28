import joblib
from sklearn.metrics import classification_report
from data_loader import load_data
from features import prepare_features

def evaluate():
    df = load_data()
    X, y, _ = prepare_features(df)

    model = joblib.load("models/model.pkl")
    y_pred = model.predict(X)

    print(classification_report(y, y_pred))

if __name__ == "__main__":
    evaluate()
