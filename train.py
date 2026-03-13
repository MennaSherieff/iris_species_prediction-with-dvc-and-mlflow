import os
import pickle
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

TRAIN_PATH = os.path.join("data", "processed", "train.csv")
TEST_PATH  = os.path.join("data", "processed", "test.csv")
MODEL_DIR  = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "rf_model.pkl")

N_ESTIMATORS  = 100
MAX_DEPTH     = None
RANDOM_STATE  = 42
EXPERIMENT    = "iris-classification"

def load_xy(path):
    df = pd.read_csv(path)
    X = df.drop(columns=["species"])
    y = df["species"]
    return X, y


def main():
    mlflow.set_experiment(EXPERIMENT)

    train_X, train_y = load_xy(TRAIN_PATH)
    test_X,  test_y  = load_xy(TEST_PATH)

    with mlflow.start_run(run_name="baseline-random-forest"):
        # Params
        params = {
            "n_estimators": N_ESTIMATORS,
            "max_depth":    MAX_DEPTH,
            "random_state": RANDOM_STATE,
        }
        mlflow.log_params(params)

        # Train
        model = RandomForestClassifier(**params)
        model.fit(train_X, train_y)

        # Evaluate
        preds   = model.predict(test_X)
        acc     = accuracy_score(test_y, preds)
        f1      = f1_score(test_y, preds, average="weighted")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_weighted", f1)
        print(f"[train] accuracy={acc:.4f}  f1={f1:.4f}")

        # Log model artifact to MLflow
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Also persist locally for DVC
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model, f)
        print(f"[train] Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    main()
