import os
import itertools
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

TRAIN_PATH = os.path.join("data", "processed", "train.csv")
TEST_PATH  = os.path.join("data", "processed", "test.csv")
EXPERIMENT = "iris-classification"

# Hyperparameter grid
N_ESTIMATORS_LIST  = [50, 100, 200]
LEARNING_RATE_LIST = [0.05, 0.1, 0.2]
MAX_DEPTH          = 3
RANDOM_STATE       = 42

def load_xy(path):
    df = pd.read_csv(path)
    X = df.drop(columns=["species"])
    y = df["species"]
    return X, y


def main():
    mlflow.set_experiment(EXPERIMENT)

    train_X, train_y = load_xy(TRAIN_PATH)
    test_X,  test_y  = load_xy(TEST_PATH)

    combos = list(itertools.product(N_ESTIMATORS_LIST, LEARNING_RATE_LIST))

    with mlflow.start_run(run_name="gbt-hyperparameter-sweep") as parent_run:
        mlflow.log_param("model_type", "GradientBoostingClassifier")
        mlflow.log_param("max_depth",  MAX_DEPTH)
        mlflow.log_param("total_combos", len(combos))

        best_acc   = -1
        best_combo = None

        for n_est, lr in combos:
            run_name = f"gbt_nest{n_est}_lr{lr}"

            with mlflow.start_run(run_name=run_name, nested=True):
                params = {
                    "n_estimators":  n_est,
                    "learning_rate": lr,
                    "max_depth":     MAX_DEPTH,
                    "random_state":  RANDOM_STATE,
                }
                mlflow.log_params(params)

                model = GradientBoostingClassifier(**params)
                model.fit(train_X, train_y)

                preds = model.predict(test_X)
                acc   = accuracy_score(test_y, preds)
                f1    = f1_score(test_y, preds, average="weighted")

                mlflow.log_metric("accuracy",    acc)
                mlflow.log_metric("f1_weighted", f1)
                mlflow.sklearn.log_model(model, artifact_path="model")

                print(f"  n_est={n_est:3d}  lr={lr}  → acc={acc:.4f}  f1={f1:.4f}")

                if acc > best_acc:
                    best_acc   = acc
                    best_combo = params

        # Log best result on parent run
        mlflow.log_metric("best_accuracy", best_acc)
        mlflow.log_params({f"best_{k}": v for k, v in best_combo.items()})
        print(f"\n[tune] Best combo: {best_combo}  accuracy={best_acc:.4f}")


if __name__ == "__main__":
    main()
