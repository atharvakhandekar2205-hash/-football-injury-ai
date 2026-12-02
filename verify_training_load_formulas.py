import pandas as pd
import numpy as np

FILE = (
    "documentation/multimodal_investigation/"
    "training_load_gps_matched.csv"
)

df = pd.read_csv(FILE)

# Only observations with all relevant values
df = df.dropna(
    subset=[
        "weekly_load",
        "atl",
        "strain",
        "monotony",
        "ctl28",
        "ctl42",
        "acwr"
    ]
)

def check_formula(name, actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    difference = np.abs(actual - predicted)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Observations:", len(actual))
    print(
        "Matching within 0.01:",
        np.isclose(
            actual,
            predicted,
            atol=0.01,
            rtol=0
        ).sum()
    )

    print("Maximum absolute error:", difference.max())
    print("Mean absolute error:", difference.mean())


# 1. ATL vs weekly load / 7

check_formula(
    "ATL = Weekly Load / 7",
    df["atl"],
    df["weekly_load"] / 7
)


# 2. Strain vs weekly load * monotony

check_formula(
    "Strain = Weekly Load * Monotony",
    df["strain"],
    df["weekly_load"] * df["monotony"]
)


# 3. Investigate possible ACWR formulas

check_formula(
    "ACWR vs ATL / CTL28",
    df["acwr"],
    df["atl"] / df["ctl28"].replace(0, np.nan)
)

check_formula(
    "ACWR vs ATL / CTL42",
    df["acwr"],
    df["atl"] / df["ctl42"].replace(0, np.nan)
)


# 4. Inspect relationships between chronic workload measures

print("\n" + "=" * 60)
print("CTL COMPARISON")
print("=" * 60)

print(
    "CTL28 / CTL42 mean ratio:",
    (
        df.loc[df["ctl42"] != 0, "ctl28"]
        /
        df.loc[df["ctl42"] != 0, "ctl42"]
    ).mean()
)

print("\nFormula verification completed.")
