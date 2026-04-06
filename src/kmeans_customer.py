import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
df = pd.read_csv("Mall_Customers.csv")
print("First 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())
X = df.iloc[:, [3, 4]].values
wcss = []
for i in range(1, 11):
    kmeans_temp = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans_temp.fit(X)
    wcss.append(kmeans_temp.inertia_)
plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.grid(True)
plt.show()
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)
plt.figure(figsize=(8,6))
plt.scatter(X[y_kmeans == 0, 0], X[y_kmeans == 0, 1], s=50, label='Cluster 1')
plt.scatter(X[y_kmeans == 1, 0], X[y_kmeans == 1, 1], s=50, label='Cluster 2')
plt.scatter(X[y_kmeans == 2, 0], X[y_kmeans == 2, 1], s=50, label='Cluster 3')
plt.scatter(X[y_kmeans == 3, 0], X[y_kmeans == 3, 1], s=50, label='Cluster 4')
plt.scatter(X[y_kmeans == 4, 0], X[y_kmeans == 4, 1], s=50, label='Cluster 5')
plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            s=200, label='Centroids')
plt.title('Customer Segments')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid(True)
plt.show()
df['Cluster'] = y_kmeans
print("\nDataset with Cluster:\n", df.head())
df.to_csv("clustered_customers.csv", index=False)
print("\n✅ File saved as clustered_customers.csv")
print("\nCluster-wise Mean Values:\n")
print(df.groupby('Cluster').mean(numeric_only=True))
print("\nDetailed Cluster Summary:\n")
summary = df.groupby('Cluster').agg({
    'Age': 'mean',
    'Annual Income (k$)': 'mean',
    'Spending Score (1-100)': 'mean'
})

print(summary)
def label_cluster(row):
    if row['Spending Score (1-100)'] > 70:
        return 'High Spender'
    elif row['Spending Score (1-100)'] < 40:
        return 'Low Spender'
    else:
        return 'Average Customer'

df['Customer_Type'] = df.apply(label_cluster, axis=1)

print("\nSample with Customer Type:\n", df.head())
df.to_csv("final_customers_with_labels.csv", index=False)
print("\n✅ Final file saved as final_customers_with_labels.csv")
