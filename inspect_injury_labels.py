from pathlib import Path
import pandas as pd
import json

ROOT = Path("datasets_80GB/soccermon/extracted/subjective")

print("=" * 75)
print("FOOTBALLAI - INJURY LABEL & TRAINING DATA INSPECTION")
print("=" * 75)

folders = [
    "injury",
    "training-load",
    "wellness",
    "illness",
    "game-performance"
]

for folder in folders:
    directory = ROOT / folder

    if not directory.exists():
        continue

    print("\n" + "=" * 75)
    print("FOLDER:", folder)
    print("=" * 75)

    for file in sorted(directory.iterdir()):
        if not file.is_file():
            continue

        print("\nFILE:", file.name)

        try:
            if file.suffix.lower() == ".csv":
                df = pd.read_csv(file)

                print("Rows:", len(df))
                print("Columns:", df.columns.tolist())
                print("Data types:")
                print(df.dtypes.to_string())

                print("\nFirst 8 records:")
                print(df.head(8).to_string(index=False))

                if len(df) > 0:
                    print("\nMissing values:")
                    print(df.isna().sum().to_string())

                    for col in df.columns:
                        if any(word in col.lower() for word in
                               ["date", "player", "injury", "type", "status"]):
                            print("\nUnique values in", col, ":")
                            print(df[col].value_counts().head(15).to_string())

            elif file.suffix.lower() == ".json":
                with open(file, "r") as f:
                    data = json.load(f)

                print("JSON type:", type(data).__name__)

                if isinstance(data, list):
                    print("Records:", len(data))
                    print("First 3 records:")
                    print(json.dumps(data[:3], indent=2)[:5000])
                elif isinstance(data, dict):
                    print("Keys:", list(data.keys()))
                    print(json.dumps(data, indent=2)[:5000])

        except Exception as e:
            print("ERROR:", e)

print("\n" + "=" * 75)
print("INSPECTION COMPLETE")
print("=" * 75)
