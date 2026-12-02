"""
Cluster-GAM analysis helpers for cluster-based age-trend workflows.

This module provides a lightweight, reusable analysis layer for workflows that:

1. Embed genes or gene trajectories into a low-dimensional representation.
2. Cluster genes using a choice of algorithms.
3. Select an appropriate number of clusters using evaluation metrics.
4. Fit GAM curves on cluster representatives or cluster-wise summaries.
5. Rank marker genes and novel candidates using cluster-level and trajectory-level scores.

The goal is to keep Dear-style cluster+GAM analysis separate from model training
pipelines, while making it easy to call from both GAM baselines and ODE/SINDy
experiments.

Design principles
-----------------
- Keep the module model-agnostic.
- Prefer explicit data structures over hidden global state.
- Support multiple cluster selection criteria.
- Produce outputs that are easy to compare across methods.
- Reuse shared preprocessing / metrics helpers from `comparison_shared` where
  possible, but do not require them for basic operation.

Expected use cases
------------------
- Reproduce PCA/DME -> clustering -> top-cluster GAM analysis.
- Compare fixed-k versus auto-selected-k clustering.
- Evaluate cluster-level coherence and marker recovery.
- Rank novel candidates from cluster assignments and trajectory summaries.

This module intentionally does not depend on the full training runner.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import json
import math
import os
import sys

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (matplotlib); checked before plotting
    plt = None

try:
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.decomposition import PCA, NMF
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
except Exception:  # pragma: no cover  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (scikit-learn); checked before use
    KMeans = None
    AgglomerativeClustering = None
    PCA = None
    NMF = None
    silhouette_score = None
    StandardScaler = None

try:
    from statsmodels.gam.api import GLMGam, BSplines
except Exception:  # pragma: no cover  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (statsmodels); checked before use
    GLMGam = None
    BSplines = None

try:
    from .comparison_shared import (
        ensure_dir,
        ensure_plot_dir,
        log,
        save_dataframe_csv,
        save_evaluation_summary,
        save_gene_rank_table,
        save_summary,
        write_json,
    )
except Exception:  # pragma: no cover
    def log(msg: str) -> None:
        print(msg)

    def ensure_dir(path: str) -> str:
        os.makedirs(path, exist_ok=True)
        return path

    def ensure_plot_dir(out_dir: str, plot_dir_name: str = "plots") -> str:
        return ensure_dir(os.path.join(out_dir, plot_dir_name))

    def save_dataframe_csv(out_dir: str, df: pd.DataFrame, filename: str) -> str:
        path = os.path.join(out_dir, filename)
        df.to_csv(path, index=False)
        return path

    def save_evaluation_summary(out_dir: str, metrics: Dict[str, Any], filename: str = "evaluation_summary.txt") -> str:
        lines = ["Evaluation summary"]
        for k, v in metrics.items():
            if isinstance(v, float):
                lines.append(f"{k}: {v:.6f}")
            else:
                lines.append(f"{k}: {v}")
        path = os.path.join(out_dir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return path

    def save_gene_rank_table(out_dir: str, rows: Sequence[Dict[str, Any]], filename: str = "gene_ranks.csv") -> str:
        path = os.path.join(out_dir, filename)
        pd.DataFrame(list(rows)).to_csv(path, index=False)
        return path

    def save_summary(out_dir: str, text: str, filename: str = "summary.txt") -> str:
        path = os.path.join(out_dir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def write_json(path: str, obj: Any) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, ensure_ascii=False)


@dataclass
class ClusterResult:
    labels: np.ndarray
    n_clusters: int
    method: str
    center_features: Optional[np.ndarray] = None
    cluster_centers: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None
    explained_variance: Optional[float] = None
    silhouette: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class GAMCurveResult:
    gene_names: List[str]
    ages: np.ndarray
    predictions: np.ndarray
    model_summaries: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None


def _as_array(x: Any) -> np.ndarray:
    if hasattr(x, "toarray"):
        return np.asarray(x.toarray())
    return np.asarray(x)


def _safe_std(x: np.ndarray, axis: int = 0, keepdims: bool = False) -> np.ndarray:
    return np.std(x, axis=axis, keepdims=keepdims) + 1e-12


def _ensure_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        return x[:, None]
    return x


def _default_gene_names(n: int) -> List[str]:
    return [f"gene_{i}" for i in range(n)]


def _infer_gene_names(adata: Any, n_genes: int) -> List[str]:
    if adata is not None and hasattr(adata, "var_names"):
        try:
            return [str(x) for x in list(adata.var_names)]
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Could not read adata.var_names: {exc}; using default gene names", file=sys.stderr)
    return _default_gene_names(n_genes)


def prepare_gene_feature_matrix(
    X: Any,
    gene_names: Optional[Sequence[str]] = None,
    standardize: bool = True,
    center: bool = True,
) -> Tuple[np.ndarray, List[str], Optional[Any]]:
    """
    Prepare a gene-feature matrix for clustering.

    Parameters
    ----------
    X:
        Input feature matrix, with shape (n_genes, n_features) or similar.
    gene_names:
        Optional gene names aligned with rows of X.
    standardize:
        Whether to z-score features across genes.
    center:
        Whether to center the matrix before standardization.

    Returns
    -------
    X_out:
        Prepared feature matrix.
    gene_names_out:
        Gene names aligned to X_out rows.
    scaler:
        Fitted scaler if standardization is used, else None.
    """
    X_arr = _ensure_2d(_as_array(X))
    if gene_names is None:
        gene_names = _default_gene_names(X_arr.shape[0])
    else:
        gene_names = [str(g) for g in gene_names]

    scaler = None
    if standardize:
        if StandardScaler is None:
            raise ImportError("scikit-learn is required for standardization")
        scaler = StandardScaler(with_mean=center, with_std=True)
        X_arr = scaler.fit_transform(X_arr)

    return X_arr, gene_names, scaler


def reduce_gene_features(
    X: np.ndarray,
    method: str = "pca",
    n_components: int = 3,
    random_state: int = 42,
    nmf_init: str = "nndsvda",
    nmf_max_iter: int = 500,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Reduce gene features to a lower-dimensional embedding.

    Supports PCA and NMF directly; other methods can be added later.
    """
    X = _ensure_2d(np.asarray(X))
    method = method.lower()
    info: Dict[str, Any] = {"method": method, "n_components": n_components}

    if method in {"pca", "dme", "dm"}:
        if PCA is None:
            raise ImportError("scikit-learn is required for PCA reduction")
        reducer = PCA(n_components=min(n_components, X.shape[1]), random_state=random_state)
        emb = reducer.fit_transform(X)
        info["explained_variance_ratio"] = reducer.explained_variance_ratio_.tolist()
        info["explained_variance_sum"] = float(np.sum(reducer.explained_variance_ratio_))
        return emb, info

    if method == "nmf":
        if NMF is None:
            raise ImportError("scikit-learn is required for NMF reduction")
        X_pos = np.maximum(X, 0.0)
        reducer = NMF(
            n_components=min(n_components, max(1, X_pos.shape[1])),
            init=nmf_init,
            max_iter=nmf_max_iter,
            random_state=random_state,
        )
        emb = reducer.fit_transform(X_pos)
        info["reconstruction_err"] = float(getattr(reducer, "reconstruction_err_", np.nan))
        return emb, info

    raise ValueError(f"Unsupported reduction method: {method}")


def _cluster_with_kmeans(X: np.ndarray, n_clusters: int, random_state: int = 42, n_init: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    if KMeans is None:
        raise ImportError("scikit-learn is required for KMeans clustering")
    model = KMeans(n_clusters=int(n_clusters), random_state=random_state, n_init=n_init)
    labels = model.fit_predict(X)
    return labels, np.asarray(model.cluster_centers_)


def _cluster_with_agglomerative(X: np.ndarray, n_clusters: int, linkage: str = "ward") -> np.ndarray:
    if AgglomerativeClustering is None:
        raise ImportError("scikit-learn is required for agglomerative clustering")
    model = AgglomerativeClustering(n_clusters=int(n_clusters), linkage=linkage)
    labels = model.fit_predict(X)
    return labels


def fit_clusters(
    X: Any,
    method: str = "kmeans",
    n_clusters: int = 3,
    random_state: int = 42,
    standardize: bool = True,
    embedding_method: str = "pca",
    embedding_components: int = 3,
    linkage: str = "ward",
) -> ClusterResult:
    """
    Fit gene clusters from a feature matrix.

    Parameters
    ----------
    X:
        Feature matrix.
    method:
        Clustering method: kmeans | correlation | agglomerative | pca | nmf
    n_clusters:
        Number of clusters.
    random_state:
        Seed for reproducibility.
    standardize:
        Whether to standardize the features before clustering.
    embedding_method:
        Reduction method used before clustering for methods that benefit from it.
    embedding_components:
        Number of reduced dimensions.
    linkage:
        Agglomerative linkage method.
    """
    X_arr = _ensure_2d(_as_array(X))
    X_prepared, _, _ = prepare_gene_feature_matrix(X_arr, standardize=standardize)

    method = method.lower()
    metadata: Dict[str, Any] = {"requested_method": method, "n_clusters": int(n_clusters)}

    if method == "correlation":
        corr = np.corrcoef(X_prepared)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        dist = 1.0 - corr
        labels = _cluster_with_agglomerative(dist, n_clusters=n_clusters, linkage=linkage)
        centers = None
        embedding = None
    elif method in {"pca", "nmf"}:
        embedding, red_info = reduce_gene_features(
            X_prepared,
            method=method,
            n_components=embedding_components,
            random_state=random_state,
        )
        labels, centers = _cluster_with_kmeans(embedding, n_clusters=n_clusters, random_state=random_state)
        metadata.update(red_info)
    elif method == "kmeans":
        embedding, red_info = reduce_gene_features(
            X_prepared,
            method=embedding_method,
            n_components=embedding_components,
            random_state=random_state,
        )
        labels, centers = _cluster_with_kmeans(embedding, n_clusters=n_clusters, random_state=random_state)
        metadata.update(red_info)
    else:
        raise ValueError(f"Unsupported clustering method: {method}")

    sil = np.nan
    if silhouette_score is not None and len(np.unique(labels)) > 1 and len(labels) > len(np.unique(labels)):
        try:
            sil = float(silhouette_score(X_prepared, labels))
        except Exception as exc:
            print(f"[STATUS: DEGRADED] silhouette_score failed: {exc}", file=sys.stderr)
            sil = np.nan

    metadata["silhouette"] = sil
    metadata["embedding_shape"] = None if method == "correlation" else list(np.asarray(embedding).shape) if embedding is not None else None

    explained_variance = None
    if "explained_variance_sum" in metadata:
        explained_variance = float(metadata["explained_variance_sum"])

    return ClusterResult(
        labels=np.asarray(labels, dtype=int),
        n_clusters=int(n_clusters),
        method=method,
        center_features=centers,
        cluster_centers=centers,
        embedding=embedding if method != "correlation" else None,
        explained_variance=explained_variance,
        silhouette=sil,
        metadata=metadata,
    )


def compute_cluster_centers(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    X = _ensure_2d(np.asarray(X))
    labels = np.asarray(labels, dtype=int)
    centers = []
    for c in sorted(np.unique(labels)):
        mask = labels == c
        if not np.any(mask):
            centers.append(np.zeros(X.shape[1], dtype=float))
        else:
            centers.append(np.mean(X[mask], axis=0))
    return np.vstack(centers)


def cluster_explained_variance(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Estimate explained variance by cluster assignment.

    This is analogous to a between-cluster variance ratio.
    """
    X = _ensure_2d(np.asarray(X))
    labels = np.asarray(labels, dtype=int)
    overall_mean = np.mean(X, axis=0)
    total_ss = np.sum((X - overall_mean) ** 2)
    if total_ss <= 0:
        return 0.0
    within_ss = 0.0
    for c in np.unique(labels):
        mask = labels == c
        if np.sum(mask) == 0:
            continue
        center = np.mean(X[mask], axis=0)
        within_ss += np.sum((X[mask] - center) ** 2)
    explained = 1.0 - (within_ss / total_ss)
    return float(max(0.0, min(1.0, explained)))


def representative_genes_by_cluster(
    X: Any,
    labels: np.ndarray,
    gene_names: Optional[Sequence[str]] = None,
    top_k: int = 10,
) -> Dict[int, List[Dict[str, Any]]]:
    """
    Rank genes in each cluster by Euclidean distance to the cluster centroid.

    Returns
    -------
    Dict[cluster_id, list of rows]
        Each row contains gene, rank, and distance.
    """
    X_arr = _ensure_2d(_as_array(X))
    labels = np.asarray(labels, dtype=int)
    if gene_names is None:
        gene_names = _default_gene_names(X_arr.shape[0])
    else:
        gene_names = [str(g) for g in gene_names]

    out: Dict[int, List[Dict[str, Any]]] = {}
    for c in sorted(np.unique(labels)):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            out[int(c)] = []
            continue
        cluster_X = X_arr[idx]
        centroid = np.mean(cluster_X, axis=0)
        dists = np.linalg.norm(cluster_X - centroid[None, :], axis=1)
        order = np.argsort(dists)
        rows = []
        for rank, local_i in enumerate(order[:top_k], start=1):
            rows.append(
                {
                    "cluster": int(c),
                    "gene": gene_names[idx[local_i]],
                    "rank": int(rank),
                    "distance": float(dists[local_i]),
                    "cluster_size": int(len(idx)),
                }
            )
        out[int(c)] = rows
    return out


def make_cluster_assignment_table(
    labels: np.ndarray,
    gene_names: Sequence[str],
    scores: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    labels = np.asarray(labels, dtype=int)
    gene_names = [str(g) for g in gene_names]
    data: Dict[str, Any] = {
        "gene": gene_names,
        "cluster": labels.astype(int),
    }
    if scores is not None:
        scores = np.asarray(scores)
        if scores.ndim == 1:
            data["score"] = scores
        else:
            for i in range(scores.shape[1]):
                data[f"score_{i}"] = scores[:, i]
    return pd.DataFrame(data)


def _quantile_bins(values: np.ndarray, q: int = 10) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.asarray([], dtype=int)
    if np.allclose(values, values[0]):
        return np.zeros_like(values, dtype=int)
    try:
        return pd.qcut(values, q=q, labels=False, duplicates="drop").to_numpy(dtype=int)
    except Exception:  # NO-SILENT-FALLBACK-EXEMPT: benign binning fallback from qcut to rank-based quantile bins on tied distributions
        ranks = pd.Series(values).rank(method="average").to_numpy()
        scaled = (ranks - ranks.min()) / max(1.0, ranks.max() - ranks.min())
        return np.clip(np.floor(scaled * q), 0, q - 1).astype(int)


def compute_decile_summary(
    gene_scores: Sequence[float],
    gene_names: Sequence[str],
    q: int = 10,
) -> pd.DataFrame:
    """
    Compute decile summaries for ranked genes.
    """
    scores = np.asarray(gene_scores, dtype=float)
    bins = _quantile_bins(scores, q=q)
    df = pd.DataFrame(
        {
            "gene": [str(g) for g in gene_names],
            "score": scores,
            "decile": bins,
        }
    )
    summary = (
        df.groupby("decile", as_index=False)
        .agg(
            n_genes=("gene", "count"),
            mean_score=("score", "mean"),
            median_score=("score", "median"),
            min_score=("score", "min"),
            max_score=("score", "max"),
        )
        .sort_values("decile")
        .reset_index(drop=True)
    )
    return summary


def compute_marker_recovery(
    ranked_rows: Sequence[Dict[str, Any]],
    marker_genes: Iterable[str],
) -> Dict[str, Any]:
    marker_set = {str(g) for g in marker_genes}
    genes = [str(row.get("gene", "")) for row in ranked_rows]
    recovered = [g for g in genes if g in marker_set]
    rank_map = {str(row.get("gene", "")): int(row.get("rank", i + 1)) for i, row in enumerate(ranked_rows)}
    ranks = [rank_map[g] for g in recovered if g in rank_map]
    return {
        "n_markers": int(len(marker_set)),
        "n_recovered": int(len(recovered)),
        "recovery_rate": float(len(recovered) / max(1, len(marker_set))),
        "mean_rank_recovered": float(np.mean(ranks)) if ranks else np.nan,
        "median_rank_recovered": float(np.median(ranks)) if ranks else np.nan,
        "recovered_genes": recovered,
    }


def compute_cluster_coherence(X: Any, labels: np.ndarray) -> Dict[str, Any]:
    X_arr = _ensure_2d(_as_array(X))
    labels = np.asarray(labels, dtype=int)
    per_cluster = []
    all_within = []
    for c in sorted(np.unique(labels)):
        idx = np.where(labels == c)[0]
        if len(idx) <= 1:
            per_cluster.append({"cluster": int(c), "size": int(len(idx)), "mean_within_distance": 0.0})
            continue
        cluster_X = X_arr[idx]
        centroid = np.mean(cluster_X, axis=0)
        dists = np.linalg.norm(cluster_X - centroid[None, :], axis=1)
        all_within.extend(list(dists))
        per_cluster.append(
            {
                "cluster": int(c),
                "size": int(len(idx)),
                "mean_within_distance": float(np.mean(dists)),
                "median_within_distance": float(np.median(dists)),
            }
        )
    return {
        "per_cluster": per_cluster,
        "mean_within_distance": float(np.mean(all_within)) if all_within else np.nan,
        "median_within_distance": float(np.median(all_within)) if all_within else np.nan,
    }


def evaluate_cluster_solution(
    X: Any,
    labels: np.ndarray,
    gene_names: Optional[Sequence[str]] = None,
    marker_genes: Optional[Iterable[str]] = None,
    ranked_rows_by_cluster: Optional[Dict[int, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    Summarize a cluster assignment in a single metrics dictionary.
    """
    X_arr = _ensure_2d(_as_array(X))
    labels = np.asarray(labels, dtype=int)
    if gene_names is None:
        gene_names = _default_gene_names(X_arr.shape[0])
    else:
        gene_names = [str(g) for g in gene_names]

    metrics: Dict[str, Any] = {
        "n_genes": int(X_arr.shape[0]),
        "n_features": int(X_arr.shape[1]),
        "n_clusters": int(len(np.unique(labels))),
        "explained_variance": cluster_explained_variance(X_arr, labels),
    }
    if silhouette_score is not None and len(np.unique(labels)) > 1 and len(labels) > len(np.unique(labels)):
        try:
            metrics["silhouette"] = float(silhouette_score(X_arr, labels))
        except Exception as exc:
            print(f"[STATUS: DEGRADED] silhouette_score failed: {exc}", file=sys.stderr)
            metrics["silhouette"] = np.nan
    else:
        metrics["silhouette"] = np.nan

    coherence = compute_cluster_coherence(X_arr, labels)
    metrics["mean_within_distance"] = coherence["mean_within_distance"]
    metrics["median_within_distance"] = coherence["median_within_distance"]

    if marker_genes is not None and ranked_rows_by_cluster is not None:
        per_cluster_recovery = {}
        for c, rows in ranked_rows_by_cluster.items():
            per_cluster_recovery[int(c)] = compute_marker_recovery(rows, marker_genes)
        metrics["marker_recovery_by_cluster"] = per_cluster_recovery

    return metrics


def choose_n_clusters(
    X: Any,
    candidate_range: Tuple[int, int] = (2, 10),
    method: str = "kmeans",
    selection_metric: str = "variance_explained",
    random_state: int = 42,
    standardize: bool = True,
    embedding_method: str = "pca",
    embedding_components: int = 3,
    marker_genes: Optional[Iterable[str]] = None,
    gene_names: Optional[Sequence[str]] = None,
    min_gain: float = 0.01,
) -> Tuple[int, pd.DataFrame, Dict[str, Any]]:
    """
    Choose the number of clusters by scanning candidate k values.

    Returns
    -------
    selected_k:
        Chosen number of clusters.
    curve_df:
        One row per candidate k.
    selection_info:
        Metadata about how the choice was made.
    """
    X_arr = _ensure_2d(_as_array(X))
    if gene_names is None:
        gene_names = _default_gene_names(X_arr.shape[0])

    lo, hi = candidate_range
    ks = list(range(int(lo), int(hi) + 1))
    rows: List[Dict[str, Any]] = []
    selection_metric = selection_metric.lower()

    for k in ks:
        cr = fit_clusters(
            X_arr,
            method=method,
            n_clusters=k,
            random_state=random_state,
            standardize=standardize,
            embedding_method=embedding_method,
            embedding_components=embedding_components,
        )
        metrics = evaluate_cluster_solution(X_arr, cr.labels, gene_names=gene_names, marker_genes=marker_genes)
        row = {
            "n_clusters": int(k),
            "explained_variance": metrics.get("explained_variance", np.nan),
            "silhouette": metrics.get("silhouette", np.nan),
            "mean_within_distance": metrics.get("mean_within_distance", np.nan),
            "median_within_distance": metrics.get("median_within_distance", np.nan),
        }
        rows.append(row)

    curve_df = pd.DataFrame(rows)

    if selection_metric == "variance_explained":
        best_idx = curve_df["explained_variance"].astype(float).idxmax()
    elif selection_metric == "silhouette":
        best_idx = curve_df["silhouette"].astype(float).idxmax()
    elif selection_metric == "coherence":
        best_idx = curve_df["mean_within_distance"].astype(float).idxmin()
    elif selection_metric == "marker_recovery":
        if marker_genes is None:
            raise ValueError("marker_genes must be provided for marker_recovery selection")
        scores = []
        for k in ks:
            cr = fit_clusters(
                X_arr,
                method=method,
                n_clusters=k,
                random_state=random_state,
                standardize=standardize,
                embedding_method=embedding_method,
                embedding_components=embedding_components,
            )
            reps = representative_genes_by_cluster(X_arr, cr.labels, gene_names=gene_names, top_k=50)
            flat_rows = [row for rows_ in reps.values() for row in rows_]
            rec = compute_marker_recovery(flat_rows, marker_genes)
            scores.append(rec["recovery_rate"])
        curve_df["marker_recovery"] = scores
        best_idx = curve_df["marker_recovery"].astype(float).idxmax()
    elif selection_metric == "composite":
        # Composite score with normalized components.
        df = curve_df.copy()
        for col in ["explained_variance", "silhouette"]:
            if col in df and df[col].notna().any():
                vals = df[col].astype(float).to_numpy()
                denom = np.nanmax(vals) - np.nanmin(vals)
                df[col + "_norm"] = (vals - np.nanmin(vals)) / denom if denom > 0 else np.zeros_like(vals)
            else:
                df[col + "_norm"] = 0.0
        if "mean_within_distance" in df and df["mean_within_distance"].notna().any():
            vals = df["mean_within_distance"].astype(float).to_numpy()
            denom = np.nanmax(vals) - np.nanmin(vals)
            # lower is better, invert
            df["mean_within_distance_norm"] = 1.0 - ((vals - np.nanmin(vals)) / denom if denom > 0 else np.zeros_like(vals))
        else:
            df["mean_within_distance_norm"] = 0.0
        composite = 0.5 * df["explained_variance_norm"] + 0.2 * df["silhouette_norm"] + 0.3 * df["mean_within_distance_norm"]
        best_idx = composite.astype(float).idxmax()
        curve_df["composite_score"] = composite
    else:
        raise ValueError(f"Unsupported selection_metric: {selection_metric}")

    selected_k = int(curve_df.loc[best_idx, "n_clusters"])
    selection_info = {
        "selection_metric": selection_metric,
        "candidate_range": [int(lo), int(hi)],
        "min_gain": float(min_gain),
        "selected_k": selected_k,
    }
    return selected_k, curve_df, selection_info


def fit_cluster_gam(
    t: Sequence[float],
    y: np.ndarray,
    spline_df: int = 5,
    spline_degree: int = 3,
    smoothing_alpha: float = 0.05,
    extrapolation_grid_points: int = 100,
    age_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Fit a GAM curve for one cluster summary or one gene.

    Parameters
    ----------
    t:
        Age values.
    y:
        Response values for a single gene or cluster summary.
    """
    # DEBUG: Log input types and initial shapes
    log(f"[DEBUG fit_cluster_gam] INPUT - t type: {type(t)}, y type: {type(y)}")
    if hasattr(t, '__len__'):
        log(f"[DEBUG fit_cluster_gam] INPUT - t len: {len(t)}")
    if hasattr(t, 'shape'):
        log(f"[DEBUG fit_cluster_gam] INPUT - t shape: {np.asarray(t).shape}")
    if hasattr(y, 'shape'):
        log(f"[DEBUG fit_cluster_gam] INPUT - y shape: {y.shape}")
    if hasattr(y, '__len__'):
        log(f"[DEBUG fit_cluster_gam] INPUT - y len: {len(y)}")

    t = np.asarray(t, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)

    # DEBUG: Log after reshape
    log(f"[DEBUG fit_cluster_gam] AFTER RESHAPE - t shape: {t.shape}, t.size: {t.size}, t dtype: {t.dtype}")
    log(f"[DEBUG fit_cluster_gam] AFTER RESHAPE - y shape: {y.shape}, y.size: {y.size}, y dtype: {y.dtype}")

    if y.size != t.size:
        n = min(y.size, t.size)
        log(f"[DEBUG fit_cluster_gam] SIZE MISMATCH DETECTED: t.size={t.size}, y.size={y.size}")
        log(f"GAM fallback alignment: truncating to {n} matched points (t={t.size}, y={y.size})")
        t = t[:n]
        y = y[:n]
        log(f"[DEBUG fit_cluster_gam] AFTER TRUNCATION - t.size: {t.size}, y.size: {y.size}")

    if age_grid is None:
        age_grid = np.linspace(float(np.min(t)), float(np.max(t)), int(extrapolation_grid_points))
    else:
        age_grid = np.asarray(age_grid, dtype=float)

    if GLMGam is None or BSplines is None:
        raise ImportError("statsmodels with GAM support is required for fit_cluster_gam")

    # GAM on aligned scalar age-response pairs.
    try:
        # DEBUG: Log dimensions before BSplines/GLMGam
        log(f"[DEBUG fit_cluster_gam] BEFORE GAM - t shape: {t.shape}, len(t): {len(t)}")
        log(f"[DEBUG fit_cluster_gam] BEFORE GAM - y shape: {y.shape}, y.size: {y.size}")

        basis_splines = BSplines(t, df=[int(spline_df)], degree=[int(spline_degree)])
        log(f"[DEBUG fit_cluster_gam] BSplines created successfully")

        exog = np.ones((len(t), 1), dtype=float)
        log(f"[DEBUG fit_cluster_gam] exog shape: {exog.shape}, len(t): {len(t)}")
        log(f"[DEBUG fit_cluster_gam] About to call GLMGam with: y.shape={y.shape}, exog.shape={exog.shape}")

        model = GLMGam(y, exog=exog, smoother=basis_splines, alpha=float(smoothing_alpha)).fit()
        pred = model.predict(exog=np.ones((len(age_grid), 1), dtype=float), exog_smooth=age_grid)
        summary = {
            "aic": float(getattr(model, "aic", np.nan)),
            "bic": float(getattr(model, "bic", np.nan)),
            "deviance": float(getattr(model, "deviance", np.nan)),
        }
    except Exception as e:
        # Simple fallback smoother if GAM fitting fails.
        print(f"[STATUS: DEGRADED] GAM fitting failed ({type(e).__name__}: {e}); using interpolation fallback", file=sys.stderr)
        log(f"[DEBUG fit_cluster_gam] EXCEPTION CAUGHT: {type(e).__name__}: {e}")
        log(f"[DEBUG fit_cluster_gam] At exception - t.shape={t.shape}, y.shape={y.shape}, t.size={t.size}, y.size={y.size}")
        log(f"GAM fitting failed, using interpolation fallback: {e}")

        # Robust fallback: handle cases with very few points
        try:
            # Remove NaN values
            valid_idx = ~(np.isnan(t) | np.isnan(y))
            if np.sum(valid_idx) < 2:
                # If fewer than 2 valid points, use constant mean
                log(f"[DEBUG fit_cluster_gam] Too few valid points ({np.sum(valid_idx)}), using constant mean")
                pred = np.full_like(age_grid, float(np.nanmean(y)))
            else:
                t_valid = t[valid_idx]
                y_valid = y[valid_idx]
                order = np.argsort(t_valid)
                t_sorted = t_valid[order]
                y_sorted = y_valid[order]

                # Ensure we have at least 2 unique time points for interpolation
                if len(np.unique(t_sorted)) < 2:
                    # All t values are the same, use constant
                    log(f"[DEBUG fit_cluster_gam] All t values are identical, using constant mean")
                    pred = np.full_like(age_grid, float(np.mean(y_sorted)))
                else:
                    # Safely interpolate
                    pred = np.interp(age_grid, t_sorted, y_sorted)
        except Exception as interp_error:
            print(f"[STATUS: DEGRADED] Fallback interpolation also failed: {interp_error}", file=sys.stderr)
            log(f"[DEBUG fit_cluster_gam] Fallback interpolation also failed: {interp_error}")
            # Final fallback: use mean value
            pred = np.full_like(age_grid, float(np.nanmean(y)))

        model = None
        summary = {"fallback": True, "reason": str(e)}

    return {
        "age_grid": np.asarray(age_grid, dtype=float),
        "predictions": np.asarray(pred, dtype=float),
        "model_summary": summary,
        "model": model,
    }


def fit_clusterwise_gam_curves(
    t: Sequence[float],
    X: np.ndarray,
    labels: np.ndarray,
    gene_names: Optional[Sequence[str]] = None,
    spline_df: int = 5,
    spline_degree: int = 3,
    smoothing_alpha: float = 0.05,
    extrapolation_grid_points: int = 100,
) -> Dict[int, Dict[str, Any]]:
    """
    Fit one GAM curve per cluster using the cluster mean trajectory.
    """
    X = _ensure_2d(np.asarray(X, dtype=float))
    labels = np.asarray(labels, dtype=int)
    t = np.asarray(t, dtype=float).reshape(-1)

    if gene_names is None:
        gene_names = _default_gene_names(X.shape[0])

    out: Dict[int, Dict[str, Any]] = {}
    for c in sorted(np.unique(labels)):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue

        # DEBUG: Log input data structure
        log(f"[DEBUG fit_clusterwise_gam_curves] CLUSTER {c}:")
        log(f"[DEBUG fit_clusterwise_gam_curves]   X shape: {X.shape}, X dtype: {X.dtype}")
        log(f"[DEBUG fit_clusterwise_gam_curves]   idx (cluster members): {len(idx)} genes")
        log(f"[DEBUG fit_clusterwise_gam_curves]   t shape: {t.shape}, t len: {len(t)}")

        # Align the response trajectory to the available time points.
        y = np.mean(X[idx], axis=0).reshape(-1)
        log(f"[DEBUG fit_clusterwise_gam_curves]   CLUSTER {c} - After mean: y shape: {y.shape}, y.size: {y.size}")

        t_aligned = t[:len(y)] if len(t) >= len(y) else np.linspace(float(np.min(t)), float(np.max(t)), len(y))
        log(f"[DEBUG fit_clusterwise_gam_curves]   CLUSTER {c} - t_aligned len: {len(t_aligned)}, t_aligned shape: {np.asarray(t_aligned).shape}")

        # Verify alignment before passing to fit_cluster_gam
        if len(y) != len(t_aligned):
            log(f"[DEBUG fit_clusterwise_gam_curves]   WARNING: y len {len(y)} != t_aligned len {len(t_aligned)}")

        log(f"[DEBUG fit_clusterwise_gam_curves]   CLUSTER {c} - Calling fit_cluster_gam with t_aligned len={len(t_aligned)}, y.size={y.size}")
        fit = fit_cluster_gam(
            t=t_aligned,
            y=y,
            spline_df=spline_df,
            spline_degree=spline_degree,
            smoothing_alpha=smoothing_alpha,
            extrapolation_grid_points=extrapolation_grid_points,
        )
        log(f"[DEBUG fit_clusterwise_gam_curves]   CLUSTER {c} - fit_cluster_gam completed")
        out[int(c)] = {
            "cluster": int(c),
            "cluster_size": int(len(idx)),
            "cluster_mean": y,
            "age_grid": fit["age_grid"],
            "predictions": fit["predictions"],
            "model_summary": fit["model_summary"],
            "members": [str(gene_names[i]) for i in idx],
        }
    return out


def build_cluster_gam_tables(
    cluster_gam_results: Dict[int, Dict[str, Any]],
    top_k: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert cluster GAM results into summary and long-form tables.
    """
    summary_rows = []
    long_rows = []
    for c, result in cluster_gam_results.items():
        age_grid = np.asarray(result["age_grid"], dtype=float)
        pred = np.asarray(result["predictions"], dtype=float)
        summary_rows.append(
            {
                "cluster": int(c),
                "cluster_size": int(result.get("cluster_size", 0)),
                "n_points": int(len(age_grid)),
                "mean_prediction": float(np.mean(pred)),
                "min_prediction": float(np.min(pred)),
                "max_prediction": float(np.max(pred)),
            }
        )
        for i, val in enumerate(pred[:top_k]):
            long_rows.append(
                {
                    "cluster": int(c),
                    "age_index": int(i),
                    "age": float(age_grid[i]),
                    "prediction": float(val),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(long_rows)


def rank_novel_candidates(
    X: Any,
    labels: np.ndarray,
    gene_names: Sequence[str],
    known_marker_genes: Optional[Iterable[str]] = None,
    top_k: int = 50,
) -> pd.DataFrame:
    """
    Rank novel candidates by cluster centrality and separation from known markers.

    The exact heuristic is intentionally simple:
    - central genes within a cluster score better
    - genes that are not known markers are eligible as novel candidates
    - cluster size contributes mildly to the score
    """
    X_arr = _ensure_2d(_as_array(X))
    labels = np.asarray(labels, dtype=int)
    gene_names = [str(g) for g in gene_names]
    known_marker_set = {str(g) for g in known_marker_genes} if known_marker_genes is not None else set()

    rows: List[Dict[str, Any]] = []
    for c in sorted(np.unique(labels)):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        cluster_X = X_arr[idx]
        centroid = np.mean(cluster_X, axis=0)
        dists = np.linalg.norm(cluster_X - centroid[None, :], axis=1)
        cluster_size = len(idx)
        for local_i, global_i in enumerate(idx):
            gene = gene_names[global_i]
            is_marker = gene in known_marker_set
            centrality = 1.0 / (1.0 + float(dists[local_i]))
            novelty_bonus = 0.0 if is_marker else 1.0
            cluster_bonus = math.log1p(cluster_size)
            score = 0.6 * centrality + 0.3 * novelty_bonus + 0.1 * cluster_bonus
            rows.append(
                {
                    "gene": gene,
                    "cluster": int(c),
                    "distance_to_centroid": float(dists[local_i]),
                    "centrality": float(centrality),
                    "is_known_marker": bool(is_marker),
                    "novelty_score": float(score),
                    "cluster_size": int(cluster_size),
                }
            )

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df
    df = df.sort_values(["novelty_score", "centrality"], ascending=[False, False]).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df.head(top_k).copy()


def summarize_cluster_gam_analysis(
    X: Any,
    t: Optional[Sequence[float]] = None,
    labels: Optional[np.ndarray] = None,
    gene_names: Optional[Sequence[str]] = None,
    method_name: str = "cluster_gam",
    marker_genes: Optional[Iterable[str]] = None,
    top_k: int = 20,
) -> Dict[str, Any]:
    """
    Build a compact summary dictionary for a cluster-GAM analysis.
    """
    X_arr = _ensure_2d(_as_array(X))
    if gene_names is None:
        gene_names = _default_gene_names(X_arr.shape[0])
    else:
        gene_names = [str(g) for g in gene_names]

    if labels is None:
        raise ValueError("labels must be provided")

    cluster_eval = evaluate_cluster_solution(
        X_arr,
        labels,
        gene_names=gene_names,
        marker_genes=marker_genes,
    )

    reps = representative_genes_by_cluster(X_arr, labels, gene_names=gene_names, top_k=top_k)
    flat_rows = [row for rows in reps.values() for row in rows]
    rep_df = pd.DataFrame(flat_rows)
    if len(rep_df) > 0:
        rep_df = rep_df.sort_values(["cluster", "rank"]).reset_index(drop=True)

    novel_df = rank_novel_candidates(
        X_arr,
        labels,
        gene_names=gene_names,
        known_marker_genes=marker_genes,
        top_k=top_k,
    )

    summary = {
        "method_name": method_name,
        "cluster_metrics": cluster_eval,
        "representatives": rep_df.to_dict(orient="records") if len(rep_df) else [],
        "novel_candidates": novel_df.to_dict(orient="records") if len(novel_df) else [],
    }
    return summary


def save_cluster_gam_outputs(
    out_dir: str,
    summary: Dict[str, Any],
    cluster_curve_df: Optional[pd.DataFrame] = None,
    cluster_assignment_df: Optional[pd.DataFrame] = None,
    representative_df: Optional[pd.DataFrame] = None,
    novel_df: Optional[pd.DataFrame] = None,
    filename_prefix: str = "cluster_gam",
) -> Dict[str, str]:
    """
    Save analysis artifacts to a directory.

    Returns a dict of saved paths.
    """
    ensure_dir(out_dir)
    paths: Dict[str, str] = {}

    summary_path = os.path.join(out_dir, f"{filename_prefix}_summary.json")
    write_json(summary_path, summary)
    paths["summary_json"] = summary_path

    if cluster_curve_df is not None:
        path = os.path.join(out_dir, f"{filename_prefix}_cluster_selection_curve.csv")
        cluster_curve_df.to_csv(path, index=False)
        paths["cluster_selection_curve"] = path

    if cluster_assignment_df is not None:
        path = os.path.join(out_dir, f"{filename_prefix}_cluster_assignments.csv")
        cluster_assignment_df.to_csv(path, index=False)
        paths["cluster_assignments"] = path

    if representative_df is not None:
        path = os.path.join(out_dir, f"{filename_prefix}_representatives.csv")
        representative_df.to_csv(path, index=False)
        paths["representatives"] = path

    if novel_df is not None:
        path = os.path.join(out_dir, f"{filename_prefix}_novel_candidates.csv")
        novel_df.to_csv(path, index=False)
        paths["novel_candidates"] = path

    return paths


def plot_cluster_selection_curve(
    curve_df: pd.DataFrame,
    out_dir: str,
    title: str = "Cluster selection curve",
    selection_metric: str = "variance_explained",
    plot_name: str = "cluster_selection_curve.png",
) -> Optional[str]:
    if plt is None or curve_df is None or len(curve_df) == 0:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    x = curve_df["n_clusters"].astype(int).to_numpy()
    if "explained_variance" in curve_df:
        ax.plot(x, curve_df["explained_variance"], marker="o", label="explained_variance")
    if "silhouette" in curve_df:
        ax.plot(x, curve_df["silhouette"], marker="s", label="silhouette")
    if "mean_within_distance" in curve_df:
        ax.plot(x, curve_df["mean_within_distance"], marker="^", label="mean_within_distance")
    if "composite_score" in curve_df:
        ax.plot(x, curve_df["composite_score"], marker="d", label="composite_score")
    ax.set_xlabel("n_clusters")
    ax.set_title(f"{title} ({selection_metric})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    ensure_dir(out_dir)
    path = os.path.join(out_dir, plot_name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_representative_gene_table(
    representative_df: pd.DataFrame,
    out_dir: str,
    plot_name: str = "cluster_representatives.png",
) -> Optional[str]:
    if plt is None or representative_df is None or len(representative_df) == 0:
        return None

    fig, ax = plt.subplots(figsize=(12, max(4, 0.4 * len(representative_df) + 1)))
    ax.axis("off")
    cols = [c for c in ["cluster", "rank", "gene", "distance", "cluster_size"] if c in representative_df.columns]
    table = ax.table(
        cellText=representative_df[cols].astype(str).values.tolist(),
        colLabels=cols,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    ax.set_title("Cluster representatives", pad=16)
    ensure_dir(out_dir)
    path = os.path.join(out_dir, plot_name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_novel_candidates(
    novel_df: pd.DataFrame,
    out_dir: str,
    plot_name: str = "novel_candidates_table.png",
) -> Optional[str]:
    if plt is None or novel_df is None or len(novel_df) == 0:
        return None

    fig, ax = plt.subplots(figsize=(12, max(4, 0.4 * len(novel_df) + 1)))
    ax.axis("off")
    cols = [c for c in ["rank", "gene", "cluster", "novelty_score", "is_known_marker", "cluster_size"] if c in novel_df.columns]
    table = ax.table(
        cellText=novel_df[cols].astype(str).values.tolist(),
        colLabels=cols,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    ax.set_title("Novel candidates", pad=16)
    ensure_dir(out_dir)
    path = os.path.join(out_dir, plot_name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_cluster_gam_analysis(
    X: Any,
    t: Optional[Sequence[float]] = None,
    gene_names: Optional[Sequence[str]] = None,
    marker_genes: Optional[Iterable[str]] = None,
    method: str = "kmeans",
    n_clusters: Any = "auto",
    selection_metric: str = "variance_explained",
    candidate_range: Tuple[int, int] = (2, 10),
    random_state: int = 42,
    standardize: bool = True,
    embedding_method: str = "pca",
    embedding_components: int = 3,
    spline_df: int = 5,
    spline_degree: int = 3,
    smoothing_alpha: float = 0.05,
    top_k: int = 20,
    out_dir: Optional[str] = None,
    plot_dir_name: str = "plots",
) -> Dict[str, Any]:
    """
    End-to-end cluster-GAM analysis.

    If n_clusters == "auto", scan candidate_range using selection_metric.
    """
    X_arr = _ensure_2d(_as_array(X))
    if gene_names is None:
        gene_names = _default_gene_names(X_arr.shape[0])
    else:
        gene_names = [str(g) for g in gene_names]

    if n_clusters == "auto":
        selected_k, curve_df, selection_info = choose_n_clusters(
            X_arr,
            candidate_range=candidate_range,
            method=method,
            selection_metric=selection_metric,
            random_state=random_state,
            standardize=standardize,
            embedding_method=embedding_method,
            embedding_components=embedding_components,
            marker_genes=marker_genes,
            gene_names=gene_names,
        )
    else:
        selected_k = int(n_clusters)
        curve_df = pd.DataFrame(
            [
                {
                    "n_clusters": int(selected_k),
                    "explained_variance": np.nan,
                    "silhouette": np.nan,
                    "mean_within_distance": np.nan,
                    "median_within_distance": np.nan,
                }
            ]
        )
        selection_info = {
            "selection_metric": selection_metric,
            "candidate_range": [int(candidate_range[0]), int(candidate_range[1])],
            "selected_k": int(selected_k),
            "fixed_k": True,
        }

    cluster_result = fit_clusters(
        X_arr,
        method=method,
        n_clusters=selected_k,
        random_state=random_state,
        standardize=standardize,
        embedding_method=embedding_method,
        embedding_components=embedding_components,
    )

    assignment_df = make_cluster_assignment_table(cluster_result.labels, gene_names)
    reps = representative_genes_by_cluster(X_arr, cluster_result.labels, gene_names=gene_names, top_k=top_k)
    representative_df = pd.DataFrame([row for rows in reps.values() for row in rows])
    if len(representative_df) > 0:
        representative_df = representative_df.sort_values(["cluster", "rank"]).reset_index(drop=True)

    novel_df = rank_novel_candidates(
        X_arr,
        cluster_result.labels,
        gene_names=gene_names,
        known_marker_genes=marker_genes,
        top_k=top_k,
    )

    cluster_eval = evaluate_cluster_solution(
        X_arr,
        cluster_result.labels,
        gene_names=gene_names,
        marker_genes=marker_genes,
    )

    gam_results = None
    gam_summary_df = None
    gam_long_df = None
    if t is not None:
        gam_results = fit_clusterwise_gam_curves(
            t=t,
            X=X_arr,
            labels=cluster_result.labels,
            gene_names=gene_names,
            spline_df=spline_df,
            spline_degree=spline_degree,
            smoothing_alpha=smoothing_alpha,
        )
        gam_summary_df, gam_long_df = build_cluster_gam_tables(gam_results, top_k=top_k)

    summary = {
        "analysis_type": "cluster_gam",
        "selected_k": int(selected_k),
        "selection_info": selection_info,
        "cluster_metrics": cluster_eval,
        "cluster_result": {
            "method": cluster_result.method,
            "silhouette": cluster_result.silhouette,
            "explained_variance": cluster_result.explained_variance,
            "metadata": cluster_result.metadata,
        },
        "representatives": representative_df.to_dict(orient="records") if len(representative_df) else [],
        "novel_candidates": novel_df.to_dict(orient="records") if len(novel_df) else [],
    }
    if gam_results is not None:
        summary["gam_available"] = True
        summary["gam_clusters"] = sorted(list(gam_results.keys()))
    else:
        summary["gam_available"] = False

    if out_dir is not None:
        ensure_dir(out_dir)
        plot_dir = ensure_plot_dir(out_dir, plot_dir_name=plot_dir_name)
        save_cluster_gam_outputs(
            out_dir,
            summary,
            cluster_curve_df=curve_df,
            cluster_assignment_df=assignment_df,
            representative_df=representative_df,
            novel_df=novel_df,
            filename_prefix="cluster_gam",
        )
        save_summary(out_dir, json.dumps(summary, indent=2, ensure_ascii=False), filename="summary.txt")
        save_evaluation_summary(out_dir, cluster_eval, filename="evaluation_summary.txt")
        if gam_summary_df is not None:
            save_dataframe_csv(gam_summary_df, os.path.join(out_dir, "cluster_gam_summary.csv"))
        if gam_long_df is not None:
            save_dataframe_csv(gam_long_df, os.path.join(out_dir, "cluster_gam_long.csv"))
        if len(curve_df) > 0:
            curve_df.to_csv(os.path.join(out_dir, "cluster_selection_curve.csv"), index=False)
        if len(assignment_df) > 0:
            assignment_df.to_csv(os.path.join(out_dir, "cluster_assignments.csv"), index=False)
        if len(representative_df) > 0:
            representative_df.to_csv(os.path.join(out_dir, "cluster_representatives.csv"), index=False)
        if len(novel_df) > 0:
            novel_df.to_csv(os.path.join(out_dir, "novel_candidates.csv"), index=False)

        plot_cluster_selection_curve(curve_df, plot_dir, selection_metric=selection_metric)
        plot_representative_gene_table(representative_df, plot_dir)
        plot_novel_candidates(novel_df, plot_dir)

    return summary


def analyze_cluster_age_trends(
    X: Any,
    t: Sequence[float],
    gene_names: Optional[Sequence[str]] = None,
    marker_genes: Optional[Iterable[str]] = None,
    method: str = "kmeans",
    n_clusters: Any = "auto",
    selection_metric: str = "variance_explained",
    candidate_range: Tuple[int, int] = (2, 10),
    random_state: int = 42,
    top_k: int = 20,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Convenience wrapper for cluster-based age-trend workflows using a trajectory matrix.
    """
    result = run_cluster_gam_analysis(
        X=X,
        t=t,
        gene_names=gene_names,
        marker_genes=marker_genes,
        method=method,
        n_clusters=n_clusters,
        selection_metric=selection_metric,
        candidate_range=candidate_range,
        random_state=random_state,
        top_k=top_k,
        **kwargs,
    )
    if "cluster_selection_curve.csv" in result:
        try:
            result["curve_df"] = pd.read_csv(result["cluster_selection_curve.csv"])
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Failed to load cluster_selection_curve.csv: {exc}", file=sys.stderr)
    return result


def summarize_selection_curve_text(curve_df: pd.DataFrame, selection_metric: str = "variance_explained") -> str:
    """
    Produce a compact text summary for logs or reports.
    """
    if curve_df is None or len(curve_df) == 0:
        return "No selection curve available.\n"
    parts = [f"Cluster selection metric: {selection_metric}"]
    cols = [c for c in ["n_clusters", "explained_variance", "silhouette", "mean_within_distance", "composite_score"] if c in curve_df.columns]
    parts.append(curve_df[cols].to_string(index=False))
    return "\n".join(parts) + "\n"


__all__ = [
    "ClusterResult",
    "GAMCurveResult",
    "analyze_cluster_age_trends",
    "build_cluster_gam_tables",
    "choose_n_clusters",
    "cluster_explained_variance",
    "compute_cluster_centers",
    "compute_cluster_coherence",
    "compute_decile_summary",
    "compute_marker_recovery",
    "evaluate_cluster_solution",
    "fit_cluster_gam",
    "fit_clusterwise_gam_curves",
    "fit_clusters",
    "make_cluster_assignment_table",
    "plot_cluster_selection_curve",
    "plot_novel_candidates",
    "plot_representative_gene_table",
    "prepare_gene_feature_matrix",
    "rank_novel_candidates",
    "reduce_gene_features",
    "representative_genes_by_cluster",
    "run_cluster_gam_analysis",
    "save_cluster_gam_outputs",
    "summarize_cluster_gam_analysis",
    "summarize_selection_curve_text",
]
