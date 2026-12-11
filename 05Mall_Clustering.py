import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

df = pd.read_csv("Mall_Customers.csv")
cols = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[cols]

# Scaling
X_scaled = StandardScaler().fit_transform(X)

# Elbow Method
wcss = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    wcss.append(model.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# K-Means
km = KMeans(n_clusters=5, random_state=42, n_init=10)
df['KMeans'] = km.fit_predict(X_scaled)

# Hierarchical Clustering and Dendrogram
dendrogram(linkage(X_scaled, method='ward'))
plt.show()

hc = AgglomerativeClustering(n_clusters=5)
df['Hierarchical'] = hc.fit_predict(X_scaled)

# Visualize clusters
sns.scatterplot(data=df, x=cols[0], y=cols[1], hue='KMeans', palette='viridis')
plt.show()

sns.scatterplot(data=df, x=cols[0], y=cols[1], hue='Hierarchical', palette='viridis')
plt.show()

print(df.groupby('KMeans')[cols].mean())
