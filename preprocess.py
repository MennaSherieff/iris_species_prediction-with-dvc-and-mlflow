"""
preprocess.py
Loads the Iris dataset from a public CSV, cleans/splits it,
and saves train.csv and test.csv to data/processed/.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ── Config ──────────────────────────────────────────────────────────────────
RAW_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
RAW_PATH = os.path.join("data", "raw", "iris.csv")
PROCESSED_DIR = os.path.join("data", "processed")
TEST_SIZE = 0.2
RANDOM_STATE = 42
# ────────────────────────────────────────────────────────────────────────────


def main():
    # 1. Load
    os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)
    df = pd.read_csv(RAW_URL)
    df.to_csv(RAW_PATH, index=False)
    print(f"[preprocess] Raw data saved → {RAW_PATH}  shape={df.shape}")

    # 2. Clean  (drop duplicates / nulls)
    df = df.drop_duplicates().dropna()

    # 3. Encode target
    df["species"] = df["species"].astype("category").cat.codes   # 0/1/2

    # 4. Split
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["species"]
    )

    # 5. Save
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    test_path = os.path.join(PROCESSED_DIR, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"[preprocess] train → {train_path}  ({len(train_df)} rows)")
    print(f"[preprocess] test  → {test_path}   ({len(test_df)} rows)")


if __name__ == "__main__":
    main()
