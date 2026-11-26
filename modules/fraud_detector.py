
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = Path("data/processed_transactions.csv")
RESULT_PATH = Path("data/anomaly_results.csv")
MODEL_PATH = Path("models/isolation_forest.pkl")

MODEL_PATH.parent.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD PROCESSED DATA
# --------------------------------------------------

def load_processed_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed dataset not found. "
            "Run the data processor first."
        )

    df = pd.read_csv(DATA_PATH)

    print("\n========== DATA LOADING ==========")
    print("Records loaded:", len(df))

    return df


# --------------------------------------------------
# 3. PREPARE MACHINE LEARNING FEATURES
# --------------------------------------------------

def prepare_features(df):

    # Ground-truth labels are kept separate.
    # They must never be used as model inputs.

    y = df["true_label"].astype(int)

    numerical_features = [
        "amount",
        "log_amount",
        "is_international",
        "account_age_days",
        "hour",
        "transaction_day",
        "transaction_month",
        "day_of_week",
        "is_night",
        "is_new_account",
        "is_high_value"
    ]

    categorical_features = [
        "transaction_type",
        "merchant_category",
        "location",
        "payment_method",
        "device_type"
    ]

    X = df[
        numerical_features + categorical_features
    ].copy()

    # Convert categorical variables into numerical
    # indicator columns using one-hot encoding.

    X = pd.get_dummies(
        X,
        columns=categorical_features,
        dtype=int
    )

    # Handle any remaining invalid values.

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    print("\n========== FEATURE PREPARATION ==========")
    print("Total model features:", X.shape[1])
    print("Ground-truth labels separated successfully.")

    return X, y


# --------------------------------------------------
# 4. SPLIT DATA INTO TRAINING AND TESTING
# --------------------------------------------------

def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\n========== DATA SPLITTING ==========")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 5. TRAIN ISOLATION FOREST
# --------------------------------------------------

def train_model(X_train):

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
        max_samples="auto",
        n_jobs=-1
    )

    model.fit(X_train)

    print("\n========== MODEL TRAINING ==========")
    print("Algorithm: Isolation Forest")
    print("Number of trees: 200")
    print("Contamination: 5%")
    print("Model training completed!")

    return model


# --------------------------------------------------
# 6. DETECT ANOMALIES
# --------------------------------------------------

def detect_anomalies(model, X_test):

    # Isolation Forest returns:
    #  1 = Normal
    # -1 = Anomaly

    raw_predictions = model.predict(X_test)

    predictions = np.where(
        raw_predictions == -1, 1, 0
    )

    # Lower decision_function values indicate
    # observations that are more anomalous.

    anomaly_scores = -model.decision_function(X_test)

    # Convert scores into relative 0-100 risk scores.
    # These are NOT calibrated fraud probabilities.

    minimum = anomaly_scores.min()
    maximum = anomaly_scores.max()

    if maximum > minimum:
        risk_scores = (
            (anomaly_scores - minimum) /
            (maximum - minimum)
        ) * 100
    else:
        risk_scores = np.zeros(len(anomaly_scores))

    print("\n========== ANOMALY DETECTION ==========")
    print("Normal predictions:", (predictions == 0).sum())
    print("Anomaly predictions:", (predictions == 1).sum())

    return predictions, anomaly_scores, risk_scores


# --------------------------------------------------
# 7. EVALUATE MODEL PERFORMANCE
# --------------------------------------------------

def evaluate_model(y_test, predictions, anomaly_scores):

    print("\n========== MODEL EVALUATION ==========")

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    auc = roc_auc_score(
        y_test, anomaly_scores
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Normal", "Anomaly"],
            zero_division=0
        )
    )

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": auc
    }


# --------------------------------------------------
# 8. SAVE DETECTION RESULTS
# --------------------------------------------------

def save_results(
    df,
    X_test,
    predictions,
    anomaly_scores,
    risk_scores
):

    results = df.loc[X_test.index].copy()

    results["anomaly_score"] = anomaly_scores
    results["risk_score"] = risk_scores
    results["predicted_label"] = predictions

    results["prediction_status"] = np.where(
        predictions == 1,
        "Suspicious",
        "Normal"
    )

    results["risk_category"] = pd.cut(
        risk_scores,
        bins=[-1, 40, 70, 100],
        labels=["Low", "Medium", "High"]
    )

    results = results.sort_values(
        "risk_score",
        ascending=False
    )

    results.to_csv(
        RESULT_PATH,
        index=False
    )

    print("\n========== RESULTS SAVED ==========")
    print("Output file:", RESULT_PATH)
    print("Total tested transactions:", len(results))

    print("\nTop 10 suspicious transactions:")

    print(
        results[
            [
                "transaction_id",
                "amount",
                "location",
                "risk_score",
                "prediction_status"
            ]
        ].head(10).to_string(index=False)
    )


# --------------------------------------------------
# 9. SAVE TRAINED MODEL
# --------------------------------------------------

def save_model(model, feature_columns):

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(feature_columns)
        },
        MODEL_PATH
    )

    print("\nModel saved to:", MODEL_PATH)


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    df = load_processed_data()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(
        X, y
    )

    model = train_model(X_train)

    predictions, anomaly_scores, risk_scores = (
        detect_anomalies(model, X_test)
    )

    metrics = evaluate_model(
        y_test,
        predictions,
        anomaly_scores
    )

    save_results(
        df,
        X_test,
        predictions,
        anomaly_scores,
        risk_scores
    )

    save_model(model, X_train.columns)

    print("\n========== FINAL SUMMARY ==========")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nFINSIGHT AI MODEL TRAINING COMPLETE!")


if __name__ == "__main__":
    main()
