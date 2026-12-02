import json
import random
import joblib

import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from models.fusion.model import MultimodalFusion


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42

EPOCHS = 500
BATCH_SIZE = 16
LEARNING_RATE = 0.001
PATIENCE = 40

DATA_PATH = Path("models/results/aligned_test_predictions.csv")

OUTPUT_DIR = Path("models/fusion/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "prediction_LSTM",
    "prediction_Transformer",
    "prediction_XGBoost"
]

TARGET = "actual_XGBoost"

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

print("DEVICE:", DEVICE)


# ==========================================
# LOAD DATA
# ==========================================

print("\n========== LOADING ALIGNED PREDICTIONS ==========")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["date", "player_name"]
).reset_index(drop=True)

if df[FEATURES + [
    TARGET,
    "actual_LSTM",
    "actual_Transformer"
]].isnull().any().any():

    raise ValueError("Missing values found.")

# Verify all three models predict the same target.

if not np.allclose(
    df[TARGET],
    df["actual_LSTM"],
    rtol=1e-4,
    atol=0.01
):
    raise ValueError("LSTM targets are not aligned.")

if not np.allclose(
    df[TARGET],
    df["actual_Transformer"],
    rtol=1e-4,
    atol=0.01
):
    raise ValueError("Transformer targets are not aligned.")

print("Observations:", len(df))
print("Players:", df["player_name"].nunique())
print("Date range:", df["date"].min(), "to", df["date"].max())


# ==========================================
# CHRONOLOGICAL SPLIT
# ==========================================

dates = np.sort(df["date"].unique())

n_dates = len(dates)

train_end = int(n_dates * 0.70)
val_end = int(n_dates * 0.85)

train_dates = dates[:train_end]
val_dates = dates[train_end:val_end]
test_dates = dates[val_end:]

train_df = df[df["date"].isin(train_dates)].copy()
val_df = df[df["date"].isin(val_dates)].copy()
test_df = df[df["date"].isin(test_dates)].copy()

print("\n========== DATA SPLITS ==========")

for name, part in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("FUSION HOLDOUT", test_df)
]:
    print(name, len(part))


# ==========================================
# PREPROCESSING
# ==========================================

X_train = train_df[FEATURES].to_numpy(dtype=np.float32)
X_val = val_df[FEATURES].to_numpy(dtype=np.float32)
X_test = test_df[FEATURES].to_numpy(dtype=np.float32)

y_train = train_df[TARGET].to_numpy(dtype=np.float32).reshape(-1, 1)
y_val = val_df[TARGET].to_numpy(dtype=np.float32).reshape(-1, 1)
y_test = test_df[TARGET].to_numpy(dtype=np.float32).reshape(-1, 1)

x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train = x_scaler.fit_transform(X_train)
X_val = x_scaler.transform(X_val)
X_test = x_scaler.transform(X_test)

y_train = y_scaler.fit_transform(y_train).flatten()
y_val = y_scaler.transform(y_val).flatten()
y_test = y_scaler.transform(y_test).flatten()

joblib.dump(x_scaler, OUTPUT_DIR / "feature_scaler.joblib")
joblib.dump(y_scaler, OUTPUT_DIR / "target_scaler.joblib")


# ==========================================
# DATALOADERS
# ==========================================

def make_loader(X, y, shuffle=False):

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )


train_loader = make_loader(X_train, y_train, True)
val_loader = make_loader(X_val, y_val)
test_loader = make_loader(X_test, y_test)


# ==========================================
# MODEL
# ==========================================

model = MultimodalFusion(
    input_size=3,
    hidden_size=16,
    dropout=0.2
).to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)


# ==========================================
# TRAINING
# ==========================================

best_val_loss = float("inf")
patience_counter = 0
history = []

best_model_path = OUTPUT_DIR / "best_fusion_model.pth"

print("\n========== TRAINING MULTIMODAL FUSION ==========")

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

            val_losses.append(
                criterion(predictions, y).item()
            )

    train_loss = float(np.mean(train_losses))
    val_loss = float(np.mean(val_losses))

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_loss
    })

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        patience_counter = 0

        torch.save(
            model.state_dict(),
            best_model_path
        )

    else:

        patience_counter += 1

    if (epoch + 1) % 25 == 0:

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train: {train_loss:.5f} | "
            f"Validation: {val_loss:.5f}"
        )

    if patience_counter >= PATIENCE:

        print("Early stopping triggered.")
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

def calculate_metrics(actual, predicted):

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted))
    }


def predict(X):

    tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():

        output = model(tensor).cpu().numpy()

    return y_scaler.inverse_transform(
        output.reshape(-1, 1)
    ).flatten()


fusion_predictions = predict(X_test)

actual = y_scaler.inverse_transform(
    y_test.reshape(-1, 1)
).flatten()


# ==========================================
# BASELINE COMPARISON
# ==========================================

results = {}

results["Fusion"] = calculate_metrics(
    actual,
    fusion_predictions
)

for column, name in [
    ("prediction_LSTM", "LSTM"),
    ("prediction_Transformer", "Transformer"),
    ("prediction_XGBoost", "XGBoost")
]:

    results[name] = calculate_metrics(
        test_df[TARGET].to_numpy(),
        test_df[column].to_numpy()
    )


print("\n========== FUSION HOLDOUT RESULTS ==========")

for name, metrics in results.items():

    print("\n", name)

    print(json.dumps(metrics, indent=4))


# ==========================================
# SAVE PREDICTIONS
# ==========================================

predictions_df = test_df[
    ["player_name", "date", TARGET] + FEATURES
].copy()

predictions_df["fusion_prediction"] = fusion_predictions

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)


# ==========================================
# SAVE ARTIFACTS
# ==========================================

torch.save(
    model.state_dict(),
    OUTPUT_DIR / "fusion_model.pth"
)

pd.DataFrame(history).to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False
)

with open(OUTPUT_DIR / "metrics.json", "w") as f:

    json.dump(
        {
            "experiment": "Multimodal late fusion",
            "task": "Next-day workload forecasting",
            "fusion_inputs": FEATURES,
            "target": TARGET,
            "observations": len(df),
            "train_observations": len(train_df),
            "validation_observations": len(val_df),
            "fusion_holdout_observations": len(test_df),
            "best_validation_loss": best_val_loss,
            "device": str(DEVICE),
            "results": results
        },
        f,
        indent=4
    )

print("\n========== FUSION TRAINING COMPLETE ==========")
print("Saved to:", OUTPUT_DIR)
