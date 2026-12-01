"""PW4 Session B: wine chemistry (unsupervised learning). Data: Forina et al."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

K = 3   # check against the elbow plot
os.makedirs("results", exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(f"results/{name}.png", dpi=150)
    plt.close()


def show(title, table):
    print(f"\n--- {title} ---")
    print(table.to_string())


# B1
wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target   # not used until B6
print(wine.DESCR)
show("describe", X.describe().T)

# B2: PCA on raw data
pca_raw = PCA().fit(X)
print("\nraw PC1 explained variance:", pca_raw.explained_variance_ratio_[0])
show("raw PC1 loadings",
     pd.Series(pca_raw.components_[0], index=X.columns).sort_values(ascending=False))

# B3: scaled PCA
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("\nmeans:", Z.mean(axis=0).round(10), "\nstds:", Z.std(axis=0))
pca = PCA().fit(Z)
ratio = pca.explained_variance_ratio_
cum = np.cumsum(ratio)
pcs = np.arange(1, len(ratio) + 1)
show("explained variance", pd.DataFrame({"ratio": ratio, "cumulative": cum}, index=pcs))
print("components for 90%:", np.argmax(cum >= 0.9) + 1)
print("PC1+PC2 keep:", cum[1])
plt.bar(pcs, ratio, label="each component")
plt.plot(pcs, cum, "o-", color="black", label="cumulative")
plt.axhline(0.9, ls="--", color="red", label="0.9")
plt.xlabel("component")
plt.ylabel("explained variance ratio")
plt.legend()
save("B3_scree")

load = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
for pc in load.columns:
    show(f"{pc} loadings", load[pc].sort_values(ascending=False))
load.to_csv("results/B_loadings.csv")
scores = pca.transform(Z)[:, :2]


def scatter(name, colors=None):
    plt.scatter(scores[:, 0], scores[:, 1], c=colors, s=15)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    save(name)


scatter("B3_pca_plane")


# B4
def kmeans(k, n_init=10, seed=0):
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init,
                  max_iter=300, random_state=seed)


print("\nk=3, n_init=1:")
for seed in range(8):
    print(f"  seed {seed}: inertia {kmeans(3, 1, seed).fit(Z).inertia_:.3f}")
print(f"  n_init=10: inertia {kmeans(3).fit(Z).inertia_:.3f}")
ks = range(1, 11)
inertia = [kmeans(k).fit(Z).inertia_ for k in ks]
show("inertia vs k", pd.Series(inertia, index=ks))
plt.plot(ks, inertia, "o-")
plt.xlabel("k")
plt.ylabel("inertia")
save("B4_elbow")

# B5
km = kmeans(K).fit(Z)
print("\ncluster sizes:", np.bincount(km.labels_))
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_),
                       columns=X.columns)
show("centres (real units)", centres.T)
show("centres (scaled, to see which differ most)",
     pd.DataFrame(km.cluster_centers_, columns=X.columns).T)
centres.to_csv("results/B_centres.csv", index_label="cluster")
scatter("B5_pca_clusters", km.labels_)

# B6: the reveal
rows = []
for name, data in [("scaled", Z), ("raw", X), ("PC1-PC2", scores)]:
    labels = kmeans(3).fit(data).labels_
    table = pd.crosstab(cultivar, labels, rownames=["cultivar"], colnames=["cluster"])
    show(f"crosstab: {name}", table)
    rows.append({"version": name,
                 "agreement": table.max(axis=0).sum() / len(cultivar)})
agreement = pd.DataFrame(rows)
show("agreement", agreement)
agreement.to_csv("results/B_agreement.csv", index=False)

# Bonus: what do labels buy you?
a, b, ca, cb = train_test_split(X, cultivar, test_size=0.25,
                                random_state=42, stratify=cultivar)
for name, model in [
        ("KNN, 13 features", make_pipeline(StandardScaler(), KNeighborsClassifier(5))),
        ("KNN, 2 PCs", make_pipeline(StandardScaler(), PCA(n_components=2),
                                     KNeighborsClassifier(5)))]:
    print(f"{name}: test accuracy {model.fit(a, ca).score(b, cb):.4f}")
