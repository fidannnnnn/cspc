"""PW4 Session A: concrete strength (supervised learning)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)

# Choose these AFTER looking at the sweeps, then rerun
K = 7
DEPTH = 5
THRESHOLD_MODEL = "knn"   # "knn" or "tree"

os.makedirs("results", exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(f"results/{name}.png", dpi=150)
    plt.close()


def show(title, table):
    print(f"\n--- {title} ---")
    print(table.to_string())


# A2: clean and look
df = pd.read_csv("data/concrete.csv")
print("duplicates:", df.duplicated().sum())
show("missing values", df.isna().sum())
df = df.drop_duplicates().reset_index(drop=True)
X = df.drop(columns="strength")
y = df["strength"]
show("describe", df.describe())
for col in ["cement", "age"]:
    plt.scatter(df[col], y, s=8)
    plt.xlabel(col)
    plt.ylabel("strength (MPa)")
    save(f"A2_strength_vs_{col}")

# A3: split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("train/test sizes:", len(X_train), len(X_test))


def reg_scores(model, Xtr, Xte, p):
    pred_tr, pred_te = model.predict(Xtr), model.predict(Xte)
    n = len(y_train)
    r2 = r2_score(y_train, pred_tr)
    return {"p": p,
            "train_RMSE": np.sqrt(mean_squared_error(y_train, pred_tr)),
            "test_RMSE": np.sqrt(mean_squared_error(y_test, pred_te)),
            "test_MAE": mean_absolute_error(y_test, pred_te),
            "train_R2": r2,
            "train_adj_R2": 1 - (1 - r2) * (n - 1) / (n - p - 1) if n > p + 1 else np.nan,
            "test_R2": r2_score(y_test, pred_te)}


# A4: linear regression
lin = LinearRegression().fit(X_train, y_train)
print(f"\nstrength [MPa] = {lin.intercept_:.4f}")
for name, b in zip(X.columns, lin.coef_):
    unit = "MPa/day" if name == "age" else "MPa/(kg/m3)"
    print(f"  {b:+.5f} * {name}   [{unit}]")
show("linear regression", pd.Series(reg_scores(lin, X_train, X_test, X.shape[1])))
plt.scatter(X_test["age"], y_test - lin.predict(X_test), s=10)
plt.axhline(0, color="black")
plt.xscale("log")
plt.xlabel("age (days)")
plt.ylabel("residual, true - predicted (MPa)")
save("A4_residuals_vs_age")

# A5: polynomial regression
rows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(PolynomialFeatures(degree=d, include_bias=False),
                         StandardScaler(), LinearRegression())
    poly.fit(X_train, y_train)
    p = poly[0].n_output_features_
    rows.append({"degree": d, **reg_scores(poly, X_train, X_test, p)})
poly_table = pd.DataFrame(rows).set_index("degree")
show("polynomial regression", poly_table)
poly_table.to_csv("results/A_polynomial.csv")

# A6: classification
y_class = (df["strength"] >= 40).astype(int)
show("class proportions", y_class.value_counts(normalize=True))
Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class)


def make_knn(k):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


rows = []
for k in [1, 3, 5, 7, 15, 25, 51, 101]:
    m = make_knn(k).fit(Xc_train, c_train)
    rows.append({"K": k, "train_acc": m.score(Xc_train, c_train),
                 "test_acc": m.score(Xc_test, c_test)})
k_table = pd.DataFrame(rows).set_index("K")
show("K sweep", k_table)
k_table.to_csv("results/A_k_sweep.csv")
k_table.plot(marker="o", logx=True, ylabel="accuracy")
save("A6_knn_sweep")

knn = make_knn(K).fit(Xc_train, c_train)
raw_knn = KNeighborsClassifier(n_neighbors=K).fit(Xc_train, c_train)
print(f"\nK={K} test accuracy: scaled {knn.score(Xc_test, c_test):.4f}, "
      f"unscaled {raw_knn.score(Xc_test, c_test):.4f}")

accs = []
for seed in range(5):
    a, b, ca, cb = train_test_split(
        X, y_class, test_size=0.2, random_state=seed, stratify=y_class)
    accs.append(make_knn(K).fit(a, ca).score(b, cb))
print("5 splits:", np.round(accs, 4))
print(f"mean {np.mean(accs):.4f}, std {np.std(accs):.4f}, "
      f"range {np.ptp(accs):.4f}")

rows = []
for depth in [1, 2, 3, 4, 5, 6, 8, None]:
    t = DecisionTreeClassifier(criterion="entropy", max_depth=depth,
                               random_state=0).fit(Xc_train, c_train)
    rows.append({"max_depth": str(depth), "leaves": t.get_n_leaves(),
                 "actual_depth": t.get_depth(),
                 "train_acc": t.score(Xc_train, c_train),
                 "test_acc": t.score(Xc_test, c_test)})
d_table = pd.DataFrame(rows).set_index("max_depth")
show("depth sweep", d_table)
d_table.to_csv("results/A_depth_sweep.csv")
d_table[["train_acc", "test_acc"]].plot(marker="o", ylabel="accuracy")
plt.xticks(range(len(d_table)), d_table.index)
save("A6_tree_sweep")

tree = DecisionTreeClassifier(criterion="entropy", max_depth=DEPTH,
                              random_state=0).fit(Xc_train, c_train)
print(f"\ntree: depth {tree.get_depth()}, leaves {tree.get_n_leaves()}")
print(export_text(tree, feature_names=list(X.columns), max_depth=2))

# A7: metrics
models = {"knn": knn, "tree": tree}


def class_scores(pred):
    tn, fp, fn, tp = confusion_matrix(c_test, pred, labels=[0, 1]).ravel()
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": accuracy_score(c_test, pred),
            "precision": precision_score(c_test, pred, zero_division=0),
            "recall": recall_score(c_test, pred),
            "F1": f1_score(c_test, pred)}


metrics = pd.DataFrame([{"model": name, **class_scores(m.predict(Xc_test))}
                        for name, m in models.items()])
show("final metrics", metrics)
metrics.to_csv("results/A_metrics.csv", index=False)

proba = models[THRESHOLD_MODEL].predict_proba(Xc_test)[:, 1]
thr = pd.DataFrame([{"threshold": t, **class_scores((proba >= t).astype(int))}
                    for t in [0.3, 0.5, 0.7, 0.9]]).set_index("threshold")
show(f"thresholds ({THRESHOLD_MODEL})", thr)
thr.to_csv("results/A_thresholds.csv")

# A8: feature importance
std_lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
imp = pd.DataFrame({"raw_coef": lin.coef_,
                    "std_coef": std_lin[-1].coef_,
                    "tree_importance": tree.feature_importances_},
                   index=X.columns)
for name, m in models.items():
    r = permutation_importance(m, Xc_test, c_test, scoring="f1",
                               n_repeats=20, random_state=0)
    imp[f"perm_{name}"] = r.importances_mean
    imp[f"perm_{name}_std"] = r.importances_std
show("importances", imp)
imp.to_csv("results/A_importances.csv")
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, col in zip(axes, ["std_coef", "tree_importance", "perm_knn"]):
    ax.barh(imp.index, imp[col])
    ax.set_title(col)
save("A8_importances")

# Bonus: physics-based features
X_log = X.assign(age=np.log(X["age"])).rename(columns={"age": "log_age"})
X_wb = X_log.assign(water=X["water"] / (X["cement"] + X["slag"] + X["ash"])
                    ).rename(columns={"water": "w_b"})
rows = []
for name, Xn in [("log(age)", X_log), ("log(age) + w/b", X_wb)]:
    a, b = Xn.loc[X_train.index], Xn.loc[X_test.index]
    m = LinearRegression().fit(a, y_train)
    rows.append({"features": name, **reg_scores(m, a, b, a.shape[1])})
show("bonus: physics features", pd.DataFrame(rows).set_index("features"))
