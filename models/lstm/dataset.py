import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "total_distance_m",
    "high_speed_distance_m",
    "sprint_distance_m",
    "player_load",
    "mean_heart_rate",
    "mean_acceleration",
    "mean_gyro",
    "sessions",
    "observations",
    "gps_dropouts",
    "suspicious_acceleration",
    "recording_days_7d",
    "recording_days_28d"
]

TARGET = "target_next_day"

SPLITS = ["train", "validation", "test"]


def prepare_data(path, sequence_length=7):

    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values(
        ["player_name", "date"]
    ).reset_index(drop=True)

    # Only retain valid target rows for evaluation.
    # Historical feature rows without targets can still
    # contribute to future input sequences.

    train_rows = df[
        df["dataset_split"] == "train"
    ]

    # Fit preprocessing exclusively on training data.

    imputer = SimpleImputer(strategy="median")

    scaler = StandardScaler()

    X_train = imputer.fit_transform(
        train_rows[FEATURES]
    )

    scaler.fit(X_train)

    # Transform all observations using training statistics.

    X_all = imputer.transform(
        df[FEATURES]
    )

    X_all = scaler.transform(X_all)

    # Scale target using training targets only.

    y_scaler = StandardScaler()

    train_targets = train_rows[TARGET].dropna()

    y_scaler.fit(
        train_targets.to_numpy().reshape(-1, 1)
    )

    y_all = np.full(len(df), np.nan)

    valid_targets = df[TARGET].notna()

    y_all[valid_targets] = y_scaler.transform(
        df.loc[valid_targets, TARGET]
        .to_numpy()
        .reshape(-1, 1)
    ).flatten()

    sequences = {
        split: {
            "X": [],
            "y": [],
            "metadata": []
        }
        for split in SPLITS
    }

    # Build sequences independently for each player.

    for player, indices in df.groupby(
        "player_name",
        sort=False
    ).groups.items():

        indices = list(indices)

        for position in range(
            sequence_length - 1,
            len(indices)
        ):

            window_indices = indices[
                position - sequence_length + 1:
                position + 1
            ]

            target_index = indices[position]

            target_row = df.iloc[target_index]

            split = target_row["dataset_split"]

            if split not in SPLITS:
                continue

            if pd.isna(y_all[target_index]):
                continue

            sequences[split]["X"].append(
                X_all[window_indices]
            )

            sequences[split]["y"].append(
                y_all[target_index]
            )

            sequences[split]["metadata"].append({
                "player_name": player,
                "date": target_row["date"],
                "next_date": target_row["next_date"],
                "actual": target_row[TARGET]
            })

    for split in SPLITS:

        sequences[split]["X"] = np.asarray(
            sequences[split]["X"],
            dtype=np.float32
        )

        sequences[split]["y"] = np.asarray(
            sequences[split]["y"],
            dtype=np.float32
        )

        sequences[split]["metadata"] = pd.DataFrame(
            sequences[split]["metadata"]
        )

    return sequences, imputer, scaler, y_scaler
