# Lab-5: Mall Customer Segmentation - K-Means + Hierarchical Clustering
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram

DATA = r""
df = pd.read_csv(f"{DATA}/Mall_Customers.csv")                                  # 1)
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]                        # 2)
Xs = StandardScaler().fit_transform(X)                                          # 3) scaling

inertia = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xs).inertia_
           for k in range(1, 11)]                                               # 4) elbow method
plt.plot(range(1, 11), inertia, "o-"); plt.xlabel("k"); plt.ylabel("Inertia")
plt.title("Elbow Method"); plt.show()                                           # k=5 (elbow point)

km = KMeans(n_clusters=5, random_state=42, n_init=10).fit(Xs)                   # 5)
df["KMeans"] = km.labels_
hc = AgglomerativeClustering(n_clusters=5).fit(Xs)                              # 6)
df["Hierarchical"] = hc.labels_

plt.figure(figsize=(8, 4))                                                      # 7) dendrogram
dendrogram(linkage(Xs, method="ward"))
plt.title("Dendrogram"); plt.show()

for label_col in ["KMeans", "Hierarchical"]:                                    # 8) scatter plots
    plt.scatter(X["Annual Income (k$)"], X["Spending Score (1-100)"],
                c=df[label_col], cmap="viridis")
    plt.xlabel("Annual Income (k$)"); plt.ylabel("Spending Score")
    plt.title(f"Customer Segments - {label_col}"); plt.show()

print(df.groupby("KMeans")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
        .agg(["mean", "count"]))                                                # 9) cluster analysis
