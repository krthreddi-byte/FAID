import time
import numpy as np
import pandas as pd
import seaborn as sns

# 1. Load & Inspect
df = sns.load_dataset("titanic")
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])

# 2. Clean (Duplicates, Missing Values, Data Types)
df = df.drop_duplicates().drop(columns=["deck"]).copy()  # Drop duplicates & >75% null column
df["age"] = df["age"].fillna(df["age"].median())         # Fill missing numeric with median
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])  # Fill missing text with mode
df["survived"] = df["survived"].astype(bool)             # Fix integer flag to boolean

# 3. Filter, Sort, Group & Aggregate
adults = df[df["age"] >= 18].sort_values(by="fare", ascending=False)
print("\nTop 3 Highest-Paying Adults:\n", adults[["sex", "age", "class", "fare"]].head(3))

summary = df.groupby("class", observed=True).agg(
    passengers=("survived", "count"),
    survival_rate=("survived", "mean"),
    avg_fare=("fare", "mean"),
).round(2)
print("\nSummary by Class:\n", summary)

# 4. NumPy Vectorized Calculation vs. Python Loop (scaled to 100,000 rows)
fares = np.tile(df["fare"].to_numpy(), 150)[:100_000]

# Python Loop
start = time.perf_counter()
loop_tax = [f * 1.18 for f in fares]
loop_time = time.perf_counter() - start

# NumPy Vectorized
start = time.perf_counter()
numpy_tax = fares * 1.18
numpy_time = time.perf_counter() - start

assert np.allclose(loop_tax, numpy_tax)
print(f"\nPython Loop:      {loop_time:.5f}s")
print(f"NumPy Vectorized: {numpy_time:.5f}s ({loop_time / numpy_time:.1f}x faster)")