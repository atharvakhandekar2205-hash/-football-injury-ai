import pandas as pd
from pathlib import Path

base = Path("datasets_80GB")

files = {
    "Original injury data":
        base / "soccermon/extracted/subjective/injury/injury.csv",

    "Injury label validation":
        base / "phase2_outputs/injury_label_validation.csv",

    "Injury validation report":
        base / "phase2_outputs/injury_validation_report.csv"
}

for name, path in files.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nFirst 10 rows:")
    print(df.head(10).to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print("\n" + "-" * 70)
