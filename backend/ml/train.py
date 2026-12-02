from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

MODEL_PATH = Path(__file__).resolve().parent.parent / "trained_models" / "injury_model.joblib"

def train_model(csv_path, target_column):
    df = pd.read_csv(csv_path)

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    df = df.dropna(subset=[target_column])

    if len(df) < 20:
        raise ValueError("At least 20 labelled rows are required.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    if y.nunique() < 2:
        raise ValueError("Target must contain at least two classes.")

    if y.value_counts().min() < 2:
        raise ValueError("Each target class needs at least two examples.")

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()

    transformers = []

    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric))

    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))

    preprocessor = ColumnTransformer(transformers)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions) * 100, 2),
        "precision": round(precision_score(
            y_test, predictions, average="weighted", zero_division=0
        ) * 100, 2),
        "recall": round(recall_score(
            y_test, predictions, average="weighted", zero_division=0
        ) * 100, 2),
        "f1_score": round(f1_score(
            y_test, predictions, average="weighted", zero_division=0
        ) * 100, 2)
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "model": model,
        "features": list(X.columns),
        "target": target_column,
        "metrics": metrics
    }, MODEL_PATH)

    return {
        "status": "trained",
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "metrics": metrics,
        "model_path": str(MODEL_PATH)
    }
