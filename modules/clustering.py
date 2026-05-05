import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap.umap_ as umap
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def compute_dynamic_features(pred_x_mean):
    x_traj = pred_x_mean.T
    v_traj = np.gradient(x_traj, axis=1)
    a_traj = np.gradient(v_traj, axis=1)

    scaler_k = StandardScaler()
    x_norm = scaler_k.fit_transform(x_traj.T).T
    v_norm = scaler_k.fit_transform(v_traj.T).T
    a_norm = scaler_k.fit_transform(a_traj.T).T

    dynamic_features = np.hstack([x_norm, v_norm, a_norm])
    return x_traj, x_norm, v_norm, a_norm, dynamic_features


def perform_kinematic_clustering(dynamic_features, n_clusters, umap_n_neighbors, umap_min_dist, umap_metric, clustering_random_state):
    """Run KMeans and UMAP on dynamic gene features and return (kmeans, labels, embedding)."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=clustering_random_state)
    cluster_labels = kmeans.fit_predict(dynamic_features)
    reducer = umap.UMAP(
        n_neighbors=umap_n_neighbors,
        min_dist=umap_min_dist,
        metric=umap_metric,
        random_state=clustering_random_state,
    )
    umap_embedding = reducer.fit_transform(dynamic_features)
    return kmeans, cluster_labels, umap_embedding


def perform_ablation_analysis(
    x_norm,
    v_norm,
    dynamic_features,
    adata_train,
    out_dir,
    umap_n_neighbors,
    umap_min_dist,
    umap_metric,
    clustering_random_state,
    ablation_min_clusters,
    ablation_max_clusters,
    target_gene_groups,
):
    mode_specs = [
        ("pos", x_norm, "Position only", "kinematic_umap_pos.png"),
        ("pos_vel", np.hstack([x_norm, v_norm]), "Position + Velocity", "kinematic_umap_pos_vel.png"),
        ("full", dynamic_features, "Position + Velocity + Acceleration", "kinematic_umap_full.png"),
    ]
    ablation_rows = []
    for mode_name, features, title_suffix, filename in mode_specs:
        reducer_ab = umap.UMAP(
            n_neighbors=umap_n_neighbors,
            min_dist=umap_min_dist,
            metric=umap_metric,
            random_state=clustering_random_state,
        )
        emb = reducer_ab.fit_transform(features)

        n_clusters_ab = int(max(ablation_min_clusters, min(ablation_max_clusters, features.shape[0] // 5)))
        kmeans_ab = KMeans(n_clusters=n_clusters_ab, random_state=clustering_random_state)
        labels_ab = kmeans_ab.fit_predict(features)

        sil = np.nan
        if len(np.unique(labels_ab)) > 1 and features.shape[0] > len(np.unique(labels_ab)):
            try:
                sil = silhouette_score(features, labels_ab)
            except Exception as e:
                print(f"Warning: silhouette failed for {mode_name}: {e}")

        ablation_rows.append(
            {
                "mode": mode_name,
                "n_genes": int(features.shape[0]),
                "n_features": int(features.shape[1]),
                "n_clusters": int(n_clusters_ab),
                "silhouette": float(sil) if sil == sil else np.nan,
                "output_file": filename,
            }
        )

        fig, ax = plt.subplots(figsize=(10, 8))
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels_ab, cmap="tab10", s=50, alpha=0.6)

        for idx in [i for i, g in enumerate(adata_train.var_names) if any(g in genes for genes in target_gene_groups.values())]:
            g = adata_train.var_names[idx]
            c_label = labels_ab[idx]
            ax.scatter(emb[idx, 0], emb[idx, 1], color="red", s=120, edgecolors="black", linewidth=1.5, zorder=5)
            ax.annotate(
                f"{g} (C{c_label})",
                (emb[idx, 0], emb[idx, 1]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5),
            )

        ax.set_title(f"Kinematic Trajectory Clustering\n{title_suffix}", fontsize=12, fontweight="bold")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        plt.colorbar(sc, ax=ax, label="Dynamic Cluster")
        ax.grid(True, alpha=0.3)

        p = os.path.join(out_dir, filename)
        plt.savefig(p, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved kinematic ablation UMAP ({mode_name}): {p} | silhouette={sil}")

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_csv = os.path.join(out_dir, "kinematic_umap_ablation_summary.csv")
    ablation_df.to_csv(ablation_csv, index=False)
    return ablation_df, ablation_csv
