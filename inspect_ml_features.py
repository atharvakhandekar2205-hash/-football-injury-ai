import pandas as pd
from pathlib import Path

base = Path("datasets_80GB/phase2_outputs")

files = [
    "daily_workload_features.parquet",
    "footballai_ml_feature_table.parquet",
    "footballai_ml_ready_dataset.parquet"
]

for filename in files:
    path = base / filename

    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_parquet(path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
