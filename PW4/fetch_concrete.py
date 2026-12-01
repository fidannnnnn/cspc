"""A1: download the UCI Concrete data (Yeh, 1998) and save it locally."""
import os
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)
X = concrete.data.features.copy()
y = concrete.data.targets.iloc[:, 0].rename("strength")
print(concrete.metadata)
print(concrete.variables.to_string())

names = ["cement", "slag", "ash", "water", "superplastic",
         "coarse_agg", "fine_agg", "age"]
# compare old and new names by eye: each pair must match
for old, new in zip(X.columns, names):
    print(f"{old!r:40} -> {new}")
X.columns = names

os.makedirs("data", exist_ok=True)
X.assign(strength=y).to_csv("data/concrete.csv", index=False)
