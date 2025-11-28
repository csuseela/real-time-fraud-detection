from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

from data_loader import load_data
from features import prepare_features

def train():
    df = load_data()
    X, y, scalers = prepare_features(df)

    # stratified split preserves fraud ratio in train & test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # handle extreme imbalance
    sm = SMOTE(sampling_strategy=0.1, random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    model = XGBClassifier(
        max_depth=4,
        learning_rate=0.1,
        n_estimators=200,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        scale_pos_weight=10,
        n_jobs=-1,
        eval_metric="logloss",
    )

    model.fit(X_train_res, y_train_res)

    # quick test evaluation
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    # save artifacts
    joblib.dump(model, "models/model.pkl")
    joblib.dump(scalers, "models/scalers.pkl")
    print("✅ Saved models/model.pkl and models/scalers.pkl")

if __name__ == "__main__":
    train()
