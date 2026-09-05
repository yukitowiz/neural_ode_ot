import cuml
import cupy as cp
import numpy as np
from cuml.manifold.umap import UMAP
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# 1. Generate sample high-dimensional data
n_samples = 526000
n_features = 100
X, y = make_blobs(n_samples=n_samples, n_features=n_features, centers=1, random_state=42)
print(X)
scaler = StandardScaler()
X_norm = scaler.fit_transform(X)
# 2. Run cuML UMAP on the GPU
# X should be a float32 NumPy array, CuPy array, or cuDF DataFrame
X_norm = X_norm.astype(np.float32)
print(X_norm)

umap = UMAP(n_epochs=1000, n_neighbors=100, min_dist=0.01, random_state=42, verbose=True, build_algo="brute_force_knn")
embedding = umap.fit_transform(X_norm)

# 3. Visualize the embedding and save as a PNG
plt.figure(figsize=(10, 8))

# Scatter plot of the 2D UMAP projection, colored by cluster labels
plt.scatter(embedding[:, 0], embedding[:, 1], c=y, metric="l1", cmap='Spectral', s=5, alpha=0.8)

plt.title('cuML UMAP Projection', fontsize=16)
plt.xlabel('UMAP 1')
plt.ylabel('UMAP 2')
plt.colorbar(label='Cluster Label')

# 4. Save the figure
plt.savefig('cuml_umap_plot.png', dpi=300, bbox_inches='tight')
plt.close()

print("UMAP projection successfully computed and saved as 'cuml_umap_plot.png'")
