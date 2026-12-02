import json
import random
import joblib

import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from models.lstm.dataset import prepare_data
from models.lstm.model import WorkloadLSTM


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42

SEQUENCE_LENGTH = 7

HIDDEN_SIZE = 64

NUM_LAYERS = 2

DROPOUT = 0.2

BATCH_SIZE = 32

EPOCHS = 100

LEARNING_RATE = 0.001

PATIENCE = 10

DATA_PATH = (
    "datasets_80GB/FINAL_MODEL_PREPARATION/"
    "final_gps_workload_with_target.csv"
)

OUTPUT_DIR = Path("models/results/lstm")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==========================================
# DEVICE
# ==========================================

if torch.backends.mps.is_available():

    DEVICE = torch.device("mps")

elif torch.cuda.is_available():

    DEVICE = torch.device("cuda")

else:

    DEVICE = torch.device("cpu")

print("\nDEVICE:", DEVICE)


# ==========================================
# LOAD DATA
# ==========================================

print("\n========== PREPARING DATA ==========")

sequences, imputer, scaler, y_scaler = prepare_data(
    DATA_PATH,
    SEQUENCE_LENGTH
)

for split in sequences:

    print(
        split,
        "sequences:",
        len(sequences[split]["X"])
    )

    if len(sequences[split]["X"]) == 0:
        raise ValueError(
            f"No sequences available for {split}"
        )


# ==========================================
# TENSORS
# ==========================================

def make_loader(split, shuffle=False):

    X = torch.tensor(
        sequences[split]["X"],
        dtype=torch.float32
    )

    y = torch.tensor(
        sequences[split]["y"],
        dtype=torch.float32
    )

    dataset = TensorDataset(X, y)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )


train_loader = make_loader("train", True)

val_loader = make_loader("validation")

test_loader = make_loader("test")


# ==========================================
# MODEL
# ==========================================

model = WorkloadLSTM(
    input_size=13,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
).to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# TRAINING
# ==========================================

best_val_loss = float("inf")

patience_counter = 0

history = []

best_model_path = OUTPUT_DIR / "best_lstm_model.pth"

print("\n========== TRAINING LSTM ==========")

for epoch in range(EPOCHS):

    model.train()

    train_losses = []

    for X, y in train_loader:

        X = X.to(DEVICE)

        y = y.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(X)

        loss = criterion(predictions, y)

        loss.backward()

        optimizer.step()

        train_losses.append(loss.item())

    model.eval()

    val_losses = []

    with torch.no_grad():

        for X, y in val_loader:

            X = X.to(DEVICE)

            y = y.to(DEVICE)

            predictions = model(X)

            loss = criterion(predictions, y)

            val_losses.append(loss.item())

    train_loss = np.mean(train_losses)

    val_loss = np.mean(val_losses)

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_loss
    })

    print(
        f"Epoch {epoch + 1:03d}/{EPOCHS} | "
        f"Train: {train_loss:.5f} | "
        f"Validation: {val_loss:.5f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        patience_counter = 0

        torch.save(
            model.state_dict(),
            best_model_path
        )

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")

        break


# ==========================================
# RESTORE BEST MODEL
# ==========================================

model.load_state_dict(
    torch.load(
        best_model_path,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# ==========================================
# EVALUATION
# ==========================================

def predict(loader):

    predictions = []

    actuals = []

    with torch.no_grad():

        for X, y in loader:

            X = X.to(DEVICE)

            output = model(X)

            predictions.extend(
                output.cpu().numpy()
            )

            actuals.extend(
                y.numpy()
            )

    predictions = y_scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    ).flatten()

    actuals = y_scaler.inverse_transform(
        np.array(actuals).reshape(-1, 1)
    ).flatten()

    return actuals, predictions


def evaluate(actual, predicted):

    return {
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),

        "R2": float(
            r2_score(actual, predicted)
        )
    }


print("\n========== FINAL EVALUATION ==========")

results = {}

for split, loader in [
    ("validation", val_loader),
    ("test", test_loader)
]:

    actual, predicted = predict(loader)

    metrics = evaluate(actual, predicted)

    results[split] = metrics

    print(f"\n{split.upper()}")

    print(
        json.dumps(
            metrics,
            indent=4
        )
    )

    metadata = sequences[split]["metadata"].copy()

    metadata["actual_next_day"] = actual

    metadata["predicted_next_day"] = predicted

    metadata.to_csv(
        OUTPUT_DIR / f"{split}_predictions.csv",
        index=False
    )


# ==========================================
# PERSISTENCE BASELINE
# ==========================================

print("\n========== PERSISTENCE BASELINE ==========")

for split in ["validation", "test"]:

    metadata = sequences[split]["metadata"]

    actual = metadata["actual"].to_numpy()

    baseline = []

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    lookup = df.set_index(
        ["player_name", "date"]
    )["total_distance_m"]

    for _, row in metadata.iterrows():

        baseline.append(
            lookup.loc[
                (row["player_name"], row["date"])
            ]
        )

    baseline_metrics = evaluate(
        actual,
        np.asarray(baseline)
    )

    print(split.upper(), baseline_metrics)

    results[split]["persistence_baseline"] = (
        baseline_metrics
    )


# ==========================================
# SAVE ARTIFACTS
# ==========================================

torch.save(
    model.state_dict(),
    OUTPUT_DIR / "lstm_model.pth"
)

joblib.dump(
    imputer,
    OUTPUT_DIR / "imputer.joblib"
)

joblib.dump(
    scaler,
    OUTPUT_DIR / "feature_scaler.joblib"
)

joblib.dump(
    y_scaler,
    OUTPUT_DIR / "target_scaler.joblib"
)

pd.DataFrame(history).to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False
)

with open(
    OUTPUT_DIR / "metrics.json",
    "w"
) as f:

    json.dump(
        {
            "experiment": "LSTM next-day workload forecasting",
            "target": "target_next_day",
            "features": [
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
            ],
            "sequence_length": SEQUENCE_LENGTH,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "device": str(DEVICE),
            "best_validation_loss": float(best_val_loss),
            "results": results
        },
        f,
        indent=4
    )

print("\n========== LSTM TRAINING COMPLETE ==========")

print("Output directory:", OUTPUT_DIR)
