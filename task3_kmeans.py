"""
Task 3: Clustering Analysis (K-Means)
Run from this folder: python task3_kmeans.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer

DATA_FILE = "datasets/clustering_sample.csv"
FEATURES = ["Feature_1", "Feature_2"]
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA_FILE)
X = df[FEATURES]
X = SimpleImputer(strategy="median").fit_transform(X)
scaled = StandardScaler().fit_transform(X)

# Elbow method
k_values = range(1, 11)
inertias = []
for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.xticks(list(k_values))
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "task3_elbow_method.png"), dpi=300)
plt.show()

# K=4 is suitable for the included demonstration dataset.
# For the official dataset, inspect the elbow graph and adjust K.
optimal_k = 4
model = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
labels = model.fit_predict(scaled)

result = df.copy()
result["Cluster"] = labels
result.to_csv(os.path.join(OUT, "task3_clustered_data.csv"), index=False)

plot_df = pd.DataFrame(X, columns=FEATURES)
plot_df["Cluster"] = labels.astype(str)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x=FEATURES[0], y=FEATURES[1], hue="Cluster", palette="Set2", s=60)
plt.title(f"K-Means Clustering (K={optimal_k})")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "task3_clusters.png"), dpi=300)
plt.show()

print("Cluster counts:")
print(result["Cluster"].value_counts().sort_index())
print("Clustering complete. See the outputs folder.")
