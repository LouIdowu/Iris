# module 4 clustering assignment
# dataset: iris.csv
# goal: group flowers based on physical measurements using k-means clustering

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# load dataset
df = pd.read_csv("iris.csv")

print("first 5 rows:")
print(df.head())

print("\nshape:")
print(df.shape)

# drop id column (not useful)
df = df.drop(columns=["Id"])

# save species separately for later validation
true_labels = df["Species"]

# drop species for clustering (unsupervised learning)
X = df.drop(columns=["Species"])

# scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# find best k using elbow method
inertia_values = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)

# plot elbow curve
plt.figure()
plt.plot(k_range, inertia_values, marker='o')
plt.title("elbow method for optimal k")
plt.xlabel("number of clusters (k)")
plt.ylabel("inertia")
plt.tight_layout()
plt.savefig("elbow_plot.png", dpi=300)
plt.show()

# choose k = 3 (expected natural grouping)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# add clusters to dataframe
df["cluster"] = clusters

# evaluate clustering
sil_score = silhouette_score(X_scaled, clusters)

print("\nsilhouette score:")
print(round(sil_score, 3))

# visualize clusters using 2 features (petal length vs petal width)
plt.figure()
plt.scatter(
    df["PetalLengthCm"],
    df["PetalWidthCm"],
    c=df["cluster"]
)
plt.title("clusters based on petal measurements")
plt.xlabel("petal length")
plt.ylabel("petal width")
plt.tight_layout()
plt.savefig("cluster_plot.png", dpi=300)
plt.show()

# compare clusters to actual species
comparison = pd.crosstab(df["cluster"], true_labels)

print("\ncluster vs actual species:")
print(comparison)

# save comparison table
comparison.to_csv("cluster_vs_species.csv")

# show sample points from each cluster
print("\nsample points from each cluster:")
for i in range(3):
    print(f"\ncluster {i}:")
    print(df[df["cluster"] == i].head(2)[
        ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
    ])

# summary table
summary_table = pd.DataFrame(
    {
        "metric": [
            "total rows",
            "features used",
            "chosen k",
            "silhouette score"
        ],
        "value": [
            len(df),
            X.shape[1],
            3,
            round(sil_score, 3)
        ]
    }
)

print("\nsummary table:")
print(summary_table)

summary_table.to_csv("cluster_summary_table.csv", index=False)

print("\nfiles created:")
print("elbow_plot.png")
print("cluster_plot.png")
print("cluster_vs_species.csv")
print("cluster_summary_table.csv")