# utils.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_and_prepare_scaling_data(file_path):
    df = pd.read_csv(file_path)

    if "scaling_action" not in df.columns:
        df["scaling_action"] = np.select(
            [df["avg_cpu"] > 70, df["avg_cpu"] < 20],
            ["scale_up", "scale_down"],
            default="maintain"
        )

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    feature_cols = [
        "avg_cpu", "core_count", "memory_mb",
        "hour", "day_of_week"
    ]

    df = df[feature_cols + ["scaling_action"]].dropna()

    X = df[feature_cols]
    y = df["scaling_action"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    return X, y_encoded, le
