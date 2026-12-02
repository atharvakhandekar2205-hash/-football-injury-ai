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
from models.transformer.model import WorkloadTransformer


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42

SEQUENCE_LENGTH = 7

INPUT_SIZE = 13

D_MODEL = 64

NHEAD = 4

NUM_LAYERS = 2

DIM_FEEDFORWARD = 128

DROPOUT = 0.2

BATCH_SIZE = 32

EPOCHS = 100

LEARNING_RATE = 0.001

PATIENCE = 10

DATA_PATH = (
    "datasets_80GB/FINAL_MODEL_PREPARATION/"
    "final_gps_workload_with_target.csv"
)

OUTPUT_DIR = Path("models/results/transformer")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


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

    count = len(sequences[split]["X"])

    print(
        split,
        "sequences:",
        count
    )

    if count == 0:

        raise ValueError(
            f"No sequences available for {split}"
        )


# ==========================================
# DATA LOADERS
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


train_loader = make_loader(
    "train",
    shuffle=True
)

val_loader = make_loader("validation")

test_loader = make_loader("test")


# ==========================================
# MODEL
# ==========================================

model = WorkloadTransformer(
    input_size=INPUT_SIZE,
    sequence_length=SEQUENCE_LENGTH,
    d_model=D_MODEL,
    nhead=NHEAD,
    num_layers=NUM_LAYERS,
    dim_feedforward=DIM_FEEDFORWARD,
    dropout=DROPOUT
).to(DEVICE)


# ==========================================
# LOSS AND OPTIMIZER
# ==========================================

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

best_model_path = (
    OUTPUT_DIR / "best_transformer_model.pth"
)

print("\n========== TRAINING TRANSFORMER ==========")

for epoch in range(EPOCHS):

    model.train()

    train_losses = []

    for X, y in train_loader:

        X = X.to(DEVICE)

        y = y.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(X)

        loss = criterion(
            predictions,
            y
        )

        loss.backward()

        optimizer.step()

        train_losses.append(
            loss.item()
        )

    # ------------------------------
    # VALIDATION
    # ------------------------------

    model.eval()

    val_losses = []

    with torch.no_grad():

        for X, y in val_loader:

            X = X.to(DEVICE)

            y = y.to(DEVICE)

            predictions = model(X)

            loss = criterion(
                predictions,
                y
            )

            val_losses.append(
                loss.item()
            )

    train_loss = float(
        np.mean(train_losses)
    )

    val_loss = float(
        np.mean(val_losses)
    )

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

    # ------------------------------
    # EARLY STOPPING
    # ------------------------------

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
# PREDICTION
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


# ==========================================
# EVALUATION
# ==========================================

def evaluate(actual, predicted):

    return {
        "MAE": float(
            mean_absolute_error(
                actual,
                predicted
            )
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    actual,
                    predicted
                )
            )
        ),

        "R2": float(
            r2_score(
                actual,
                predicted
            )
        )
    }


# ==========================================
# EVALUATE VALIDATION AND TEST
# ==========================================

print("\n========== FINAL EVALUATION ==========")

results = {}

for split, loader in [
    ("validation", val_loader),
    ("test", test_loader)
]:

    actual, predicted = predict(loader)

    metrics = evaluate(
        actual,
        predicted
    )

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

raw_df = pd.read_csv(DATA_PATH)

raw_df["date"] = pd.to_datetime(
    raw_df["date"]
)

raw_df = raw_df.sort_values(
    ["player_name", "date"]
)

baseline_lookup = raw_df.set_index(
    ["player_name", "date"]
)["total_distance_m"]


for split in ["validation", "test"]:

    metadata = sequences[split]["metadata"]

    baseline_predictions = []

    for _, row in metadata.iterrows():

        key = (
            row["player_name"],
            pd.Timestamp(row["date"])
        )

        try:

            baseline_value = baseline_lookup.loc[key]

            if isinstance(baseline_value, pd.Series):
                baseline_value = baseline_value.iloc[-1]

            baseline_predictions.append(
                float(baseline_value)
            )

        except KeyError:

            baseline_predictions.append(
                np.nan
            )

    baseline_predictions = np.asarray(
        baseline_predictions
    )

    valid = np.isfinite(
        baseline_predictions
    )

    baseline_metrics = evaluate(
        metadata.loc[
            valid,
            "actual"
        ].to_numpy(),
        baseline_predictions[valid]
    )

    results[split]["persistence_baseline"] = (
        baseline_metrics
    )

    print(
        f"\n{split.upper()} PERSISTENCE BASELINE"
    )

    print(
        json.dumps(
            baseline_metrics,
            indent=4
        )
    )


# ==========================================
# SAVE ARTIFACTS
# ==========================================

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
            "experiment": "Transformer next-day workload forecasting",
            "target": "target_next_day",
            "input_features": INPUT_SIZE,
            "sequence_length": SEQUENCE_LENGTH,
            "d_model": D_MODEL,
            "attention_heads": NHEAD,
            "encoder_layers": NUM_LAYERS,
            "feedforward_dimension": DIM_FEEDFORWARD,
            "dropout": DROPOUT,
            "device": str(DEVICE),
            "best_validation_loss": best_val_loss,
            "results": results
        },
        f,
        indent=4
    )


torch.save(
    model.state_dict(),
    OUTPUT_DIR / "transformer_model.pth"
)


print("\n======================================")
print("TRANSFORMER TRAINING COMPLETED")
print("======================================")

print("\nSaved files in:", OUTPUT_DIR)
