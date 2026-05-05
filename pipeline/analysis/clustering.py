from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from pipeline.utils.constants import DEFAULT_UMAP_METRIC, DEFAULT_UMAP_MIN_DIST, DEFAULT_UMAP_N_NEIGHBORS


def optimize_umap_clustering(features: np.ndarray, n_clusters: int | None = None):
    import umap.umap_ as umap

    reducer = umap.UMAP(
        n_neighbors=DEFAULT_UMAP_N_NEIGHBORS,
        min_dist=DEFAULT_UMAP_MIN_DIST,
        metric=DEFAULT_UMAP_METRIC,
        random_state=42,
    )
    embedding = reducer.fit_transform(features)
    if n_clusters is None:
        n_clusters = max(2, min(8, len(features) // 5))
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=5).fit_predict(embedding)
    score = silhouette_score(embedding, labels) if len(set(labels)) > 1 else -1.0
    return {"embedding": embedding, "labels": labels, "silhouette": float(score), "n_clusters": int(n_clusters)}
