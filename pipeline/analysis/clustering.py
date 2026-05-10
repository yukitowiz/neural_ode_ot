from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from pipeline.utils.constants import DEFAULT_UMAP_METRIC, DEFAULT_UMAP_MIN_DIST, DEFAULT_UMAP_N_NEIGHBORS


def compute_dynamic_features(pred_x_mean: np.ndarray):
    """Extracts position, velocity, and acceleration features from mean trajectories."""
    from sklearn.preprocessing import StandardScaler
    x_traj = pred_x_mean.T
    v_traj = np.gradient(x_traj, axis=1)
    a_traj = np.gradient(v_traj, axis=1)

    scaler = StandardScaler()
    x_norm = scaler.fit_transform(x_traj.T).T
    v_norm = scaler.fit_transform(v_traj.T).T
    a_norm = scaler.fit_transform(a_traj.T).T

    dynamic_features = np.hstack([x_norm, v_norm, a_norm])
    return x_traj, x_norm, v_norm, a_norm, dynamic_features


def perform_kinematic_clustering(
    dynamic_features: np.ndarray,
    n_clusters: int,
    umap_n_neighbors: int,
    umap_min_dist: float,
    umap_metric: str,
    random_state: int
):
    """Performs KMeans clustering and UMAP embedding on kinematic features."""
    import umap.umap_ as umap
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=5,
        verbose=2
    )
    labels = kmeans.fit_predict(dynamic_features)
    reducer = umap.UMAP(
        n_neighbors=umap_n_neighbors,
        min_dist=umap_min_dist,
        metric=umap_metric,
        random_state=random_state,
        verbose=True,
        tqdm_kwds={'desc': 'UMAP embedding', 'disable': False}
    )
    embedding = reducer.fit_transform(dynamic_features)
    return kmeans, labels, embedding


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
