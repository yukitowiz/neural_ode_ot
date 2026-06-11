from __future__ import annotations

import numpy as np
# import umap.umap_ as umap
import cuml.manifold.umap as umap
import torch
import ot
import leidenalg
import igraph as ig
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.neighbors import kneighbors_graph
from scipy.spatial.distance import pdist, squareform
from tqdm.auto import tqdm

from pipeline.utils.constants import DEFAULT_UMAP_METRIC, DEFAULT_UMAP_MIN_DIST, DEFAULT_UMAP_N_NEIGHBORS


def compute_dynamic_features(pred_x_mean: np.ndarray):
    """Extracts position, velocity, and acceleration features from mean trajectories."""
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
    )
    embedding = reducer.fit_transform(dynamic_features)
    return kmeans, labels, embedding


def optimize_umap_clustering(features: np.ndarray, n_clusters: int | None = None):

    reducer = umap.UMAP(
        n_neighbors=DEFAULT_UMAP_N_NEIGHBORS,
        min_dist=DEFAULT_UMAP_MIN_DIST,
        metric=DEFAULT_UMAP_METRIC,
        random_state=42,
        verbose=True,
    )
    embedding = reducer.fit_transform(features)
    if n_clusters is None:
        n_clusters = max(2, min(8, len(features) // 5))
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=5).fit_predict(embedding)
    score = silhouette_score(embedding, labels) if len(set(labels)) > 1 else -1.0
    return {"embedding": embedding, "labels": labels, "silhouette": float(score), "n_clusters": int(n_clusters)}

class KinematicTrajectoryAnalyzer:
    """
    キネマティックデータ（トラジェクトリ）の分離度向上と
    最適クラスタ数の自動決定を行うための統合解析クラス。
    """
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.distance_matrix = None
        self.umap_embedding = None



    def compute_wasserstein_distance_matrix(self, data_trajectories, reg=0.1, method='batched'):
        """
        トラジェクトリデータ間のWasserstein距離（Sinkhorn近似）を計算し、
        事前計算距離行列を構築する。PyTorchを用いてGPUで計算を行う。
        メモリ制約に応じてバッチ処理と一括処理を切り替え可能。

        Parameters:
        -----------
        data_trajectories : ndarray, shape (n_samples, n_time_steps)
            時間ステップごとのキネマティック特徴量または遺伝子発現プロファイル。
        reg : float
            Sinkhornアルゴリズムにおけるエントロピー正則化パラメータ。
        method : str, 'batched' or 'oneshot'
            'batched' : 1対Nの並列計算をN回ループする（省VRAM、安定して高速）
            'oneshot' : N*Nの完全一括行列演算（超高速だが、サンプル数とTime Step数によっては大容量VRAM必須）

        Returns:
        --------
        distance_matrix : ndarray, shape (n_samples, n_samples)
        """
        n_samples, n_steps = data_trajectories.shape
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Computing Sinkhorn-Wasserstein distance matrix on {device} (Method: {method})...")

        # 時間ステップ間の基礎コスト行列を計算（時間的距離）
        time_points = np.arange(n_steps).reshape(-1, 1)
        cost_matrix = squareform(pdist(time_points, metric='euclidean'))
        cost_matrix_t = torch.tensor(cost_matrix, dtype=torch.float32, device=device)

        # 画像4〜6に見られるような負の値を持つトラジェクトリの位相を揃えるため、非負化・正規化を行う
        data_traj_t = torch.tensor(data_trajectories, dtype=torch.float32, device=device)
        data_min = torch.min(data_traj_t, dim=1, keepdim=True).values
        data_pos = data_traj_t - data_min + 1e-9
        data_dist = data_pos / torch.sum(data_pos, dim=1, keepdim=True)

        if method == 'oneshot':
            # サンプル数 N や Time Step が巨大な場合、VRAM不足(OOM)になる点に注意
            A_exp = data_dist.unsqueeze(1).expand(n_samples, n_samples, n_steps).reshape(-1, n_steps).T
            B_exp = data_dist.unsqueeze(0).expand(n_samples, n_samples, n_steps).reshape(-1, n_steps).T

            # 一括計算
            w_dists = ot.sinkhorn2(A_exp, B_exp, cost_matrix_t, reg)
            dist_matrix_t = w_dists.reshape(n_samples, n_samples)

        elif method == 'batched':
            # VRAMを節約しつつ、GPUの並列計算の恩恵を受ける実用的な設定
            dist_matrix_t = torch.zeros((n_samples, n_samples), device=device)
            data_dist_T = data_dist.T

            for i in tqdm(range(n_samples), desc="Computing Wasserstein distances"):
                # 1つのトラジェクトリと、他の全トラジェクトリ群の距離を一括計算
                dist_matrix_t[i, :] = ot.sinkhorn2(data_dist_T[:, i], data_dist_T, cost_matrix_t, reg)

        else:
            raise ValueError("method parameter must be either 'batched' or 'oneshot'")

        self.distance_matrix = dist_matrix_t.cpu().numpy()
        return self.distance_matrix

    def generate_umap_embedding(self, n_neighbors=15, min_dist=0.1):
        """
        事前計算されたWasserstein距離行列を用いて cuML の UMAP 空間を構築する。
        """
        if self.distance_matrix is None:
            raise ValueError("Distance matrix must be computed first.")

        n_samples = self.distance_matrix.shape[0]

        # cuML UMAP に最適化するため、N x N の距離行列から K近傍グラフを抽出する。
        # 自身 (距離0) がインデックス0に来るため、1 から n_neighbors+1 までを取得する。
        sorted_indices = np.argsort(self.distance_matrix, axis=1)
        knn_indices = sorted_indices[:, 1:n_neighbors+1].astype(np.int64)
        knn_dists = np.take_along_axis(self.distance_matrix, knn_indices, axis=1).astype(np.float32)

        # cuML.manifold.UMAPの初期化 (metric='precomputed' は非対応なため、precomputed_knn を使用)
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            precomputed_knn=(knn_indices, knn_dists),
            random_state=self.random_state
        )
        print("Generating cuML UMAP embedding based on precomputed Wasserstein distances...")

        # cuMLの制限上、precomputed_knn を指定した場合でもダミーの入力 X が必要となる
        dummy_X = np.zeros((n_samples, 1), dtype=np.float32)
        self.umap_embedding = reducer.fit_transform(dummy_X)
        return self.umap_embedding

    def auto_cluster_leiden(self, n_neighbors=15, resolution=1.0):
        """
        Wasserstein距離行列からKNNグラフを構築し、Leidenアルゴリズムでクラスタリングを行う。
        UMAPと同じ構造を利用し、クラスタ数は解像度パラメータにより自動決定される。
        """
        if self.distance_matrix is None:
            raise ValueError("Distance matrix must be computed first.")

        print("Building KNN graph and running Leiden algorithm...")
        # 1. 距離行列からK近傍グラフ（隣接行列）を構築
        knn_graph = kneighbors_graph(
            self.distance_matrix,
            n_neighbors=n_neighbors,
            mode='distance',
            metric='precomputed',
            include_self=False
        )

        # 2. 距離を類似度（エッジの重み）に変換
        weights = knn_graph.data
        # 距離が近いほど重みが大きくなるようガウシアンカーネル的な変換を適用
        weights = np.exp(-weights / np.median(weights))
        knn_graph.data = weights

        # 3. igraphのグラフオブジェクトに変換
        sources, targets = knn_graph.nonzero()
        edges = list(zip(sources, targets))
        g = ig.Graph(edges=edges, directed=False)
        g.es['weight'] = knn_graph.data

        # 4. Leidenアルゴリズムの実行 (モジュラリティ最適化)
        partition = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights=g.es['weight'],
            resolution_parameter=resolution
        )

        labels = np.array(partition.membership)
        n_clusters = len(set(labels))

        print(f"Leiden algorithm dynamically discovered {n_clusters} connected clusters.")
        return labels, n_clusters

    def auto_cluster_hdbscan(self, min_cluster_size=5):
        """HDBSCANを用いた非パラメトリックな自動クラスタリング"""
        if self.distance_matrix is None:
            raise ValueError("Distance matrix must be computed first.")

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            metric='precomputed'
        )
        labels = clusterer.fit_predict(self.distance_matrix)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        return labels, n_clusters
