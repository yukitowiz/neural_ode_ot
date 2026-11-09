from __future__ import annotations

import os

# import umap.umap_ as umap
import cuml.manifold.umap as umap
import hdbscan
import igraph as ig
import leidenalg
import matplotlib.pyplot as plt
import numpy as np
import ot
import seaborn as sns
import torch
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from pipeline.utils.constants import (
    DEFAULT_UMAP_METRIC,
    DEFAULT_UMAP_MIN_DIST,
    DEFAULT_UMAP_N_NEIGHBORS,
)


def compute_dynamic_features(
    pred_x_mean: np.ndarray,
    t_grid: np.ndarray | None = None,
):
    """Extracts position, velocity, and acceleration features from mean trajectories."""
    # Check if pred_x_mean is already [genes, T] or [T, genes]
    if t_grid is not None and len(t_grid) > 1 and pred_x_mean.shape[1] == len(t_grid):
        x_traj = pred_x_mean
    elif t_grid is not None and len(t_grid) > 1 and pred_x_mean.shape[0] == len(t_grid):
        x_traj = pred_x_mean.T
    else:
        # Default backward compatibility: assume [T, genes] -> transpose to [genes, T]
        x_traj = pred_x_mean.T

    if t_grid is not None and len(t_grid) == x_traj.shape[1] and len(t_grid) > 1:
        t_arr = np.asarray(t_grid, dtype=np.float64)
        v_traj = np.gradient(x_traj, t_arr, axis=1)
        a_traj = np.gradient(v_traj, t_arr, axis=1)
    else:
        v_traj = np.gradient(x_traj, axis=1)
        a_traj = np.gradient(v_traj, axis=1)

    scaler = StandardScaler()
    x_norm = scaler.fit_transform(
        x_traj.T
    ).T  # scale [T, genes] and transpose to [genes, T]
    v_norm = scaler.fit_transform(v_traj.T).T
    a_norm = scaler.fit_transform(a_traj.T).T

    dynamic_features = np.hstack([x_norm, v_norm, a_norm])
    return x_traj, v_traj, a_traj, x_norm, v_norm, a_norm, dynamic_features


def perform_kinematic_clustering(
    dynamic_features: np.ndarray,
    n_clusters: int,
    umap_n_neighbors: int,
    umap_min_dist: float,
    umap_metric: str,
    random_state: int,
):
    """Performs KMeans clustering and UMAP embedding on kinematic features."""
    kmeans = KMeans(
        n_clusters=n_clusters, random_state=random_state, n_init=5, verbose=2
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
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=5).fit_predict(
        embedding
    )
    score = silhouette_score(embedding, labels) if len(set(labels)) > 1 else -1.0
    return {
        "embedding": embedding,
        "labels": labels,
        "silhouette": float(score),
        "n_clusters": int(n_clusters),
    }


class KinematicTrajectoryAnalyzer:
    """
    キネマティックデータ（トラジェクトリ）の分離度向上と
    最適クラスタ数の自動決定を行うための統合解析クラス。
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        # self.distance_matrix = None
        # self.umap_embedding = None

    def compute_wasserstein_distance_matrix(
        self, data_trajectories, reg=0.1, method="batched"
    ):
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
        print(
            f"Computing Sinkhorn-Wasserstein distance matrix on {device} (Method: {method})..."
        )

        # 時間ステップ間の基礎コスト行列を計算（時間的距離）
        time_points = np.arange(n_steps).reshape(-1, 1)
        cost_matrix = squareform(pdist(time_points, metric="euclidean"))
        # 【重要】アンダーフロー対策：コスト行列を最大値で割り、に正規化する
        # cost_matrix = cost_matrix / np.max(cost_matrix)
        cost_matrix_t = torch.tensor(cost_matrix, dtype=torch.float32, device=device)

        # 画像4〜6に見られるような負の値を持つトラジェクトリの位相を揃えるため、非負化・正規化を行う
        data_traj_t = torch.tensor(
            data_trajectories, dtype=torch.float32, device=device
        )
        data_min = torch.min(data_traj_t, dim=1, keepdim=True).values
        data_pos = data_traj_t - data_min + 1e-9
        data_dist = data_pos / torch.sum(data_pos, dim=1, keepdim=True)

        if method == "oneshot":
            # サンプル数 N や Time Step が巨大な場合、VRAM不足(OOM)になる点に注意
            A_exp = (
                data_dist.unsqueeze(1)
                .expand(n_samples, n_samples, n_steps)
                .reshape(-1, n_steps)
                .T
            )
            B_exp = (
                data_dist.unsqueeze(0)
                .expand(n_samples, n_samples, n_steps)
                .reshape(-1, n_steps)
                .T
            )

            # 一括計算
            w_dists = ot.sinkhorn2(A_exp, B_exp, cost_matrix_t, reg, numItermax=1000)
            dist_matrix_t = w_dists.reshape(n_samples, n_samples)

        elif method == "batched":
            # VRAMを節約しつつ、GPUの並列計算の恩恵を受ける実用的な設定
            dist_matrix_t = torch.zeros((n_samples, n_samples), device=device)
            data_dist_T = data_dist.T

            for i in tqdm(range(n_samples), desc="Computing Wasserstein distances"):
                # 1つのトラジェクトリと、他の全トラジェクトリ群の距離を一括計算
                dist_matrix_t[i, :] = ot.sinkhorn2(
                    data_dist_T[:, i], data_dist_T, cost_matrix_t, reg, numItermax=1000
                )

        else:
            raise ValueError("method parameter must be either 'batched' or 'oneshot'")

        distance_matrix = dist_matrix_t.cpu().numpy()
        return distance_matrix

    def compute_integrated_kinematic_distance_closed(
        self, pos_data, vel_data=None, acc_data=None, t_step=5000
    ):
        n_samples, n_steps = pos_data.shape
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Computing Exact 1D Wasserstein distances on {device}...")

        def get_exact_wasserstein_1d(data):
            # 1. Z-score化された波形の形状を維持しつつ非負の確率分布に変換 (Shift & L1 Normalize)
            data_t = torch.tensor(data, dtype=torch.float32, device=device)
            data_min = torch.min(data_t, dim=1, keepdim=True).values
            data_pos = data_t - data_min + 1e-9
            data_dist = data_pos / torch.sum(data_pos, dim=1, keepdim=True)

            # 2. 確率分布を累積分布関数 (CDF) に変換
            data_cdf = torch.cumsum(data_dist, dim=1)

            # 3. CDF間のL1距離 (Manhattan距離) をバッチ処理で高速計算
            dist_matrix_cpu = np.zeros((n_samples, n_samples), dtype=np.float32)

            for i in tqdm(range(0, n_samples, t_step), desc="Exact 1D OT"):
                end_i = min(i + t_step, n_samples)
                batch_cdf = data_cdf[i:end_i, :]

                # cdist(p=1.0) により、CDF間のL1距離を計算（これが数学的に正確な1D Wasserstein距離です）
                batch_dists = torch.cdist(batch_cdf, data_cdf, p=1.0)

                # 最大コスト (n_steps - 1) で割ることで、元の正規化コスト行列とスケールを完全に一致させる
                batch_dists = batch_dists / (n_steps - 1)

                dist_matrix_cpu[i:end_i, :] = batch_dists.cpu().numpy()

            return dist_matrix_cpu

        # 各特徴量の距離行列を独立して計算し、加算する
        print("Computing Position distance matrix...")
        dist_total = get_exact_wasserstein_1d(pos_data)

        num_features = 1
        if vel_data is not None:
            print("Computing Velocity distance matrix...")
            dist_total += get_exact_wasserstein_1d(vel_data)
            num_features += 1

        if acc_data is not None:
            print("Computing Acceleration distance matrix...")
            dist_total += get_exact_wasserstein_1d(acc_data)
            num_features += 1

        distance_matrix = dist_total / num_features
        return distance_matrix

    def compute_integrated_kinematic_distance(
        self,
        pos_data,
        vel_data=None,
        acc_data=None,
        reg=0.1,
        method="batched",
        target_chunk_step=None,
    ):
        """
        位置・速度・加速度の独立した時間波形から、統合されたWasserstein距離行列を計算する。
        各特徴量の距離行列を個別に計算し、最後に平均化することで特徴量の混交（アーティファクト）を防ぐ。

        Parameters:
        -----------
        pos_data, vel_data, acc_data : ndarray, shape (n_genes, n_time_steps)
            遺伝子ごとのZ-score化（行方向のスケーリング）が既に適用された時系列波形。
        reg : float
            Sinkhornアルゴリズムにおけるエントロピー正則化パラメータ。
        method : str, 'batched', 'batched_chunked', or 'oneshot'
            'batched' : 省VRAM、安定して高速。
            'batched_chunked' : ターゲット側のチャンク分割を用いてVRAMを抑える。
            'oneshot' : 超高速だが、大容量VRAM必須。
        target_chunk_step : int or None
            'batched_chunked' メソッドでのターゲット側のチャンクサイズ。None の場合は n_samples と同じサイズ。
        """
        n_samples, n_steps = pos_data.shape
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(
            f"Computing integrated Wasserstein distances on {device} (Method: {method})..."
        )

        # 1. 時間軸のコスト行列（共通）
        time_points = np.arange(n_steps).reshape(-1, 1)
        cost_matrix = squareform(pdist(time_points, metric="euclidean"))

        # 【重要】アンダーフロー対策：コスト行列を最大値で割り、に正規化する
        cost_matrix = cost_matrix / np.max(cost_matrix)

        cost_matrix_t = torch.tensor(cost_matrix, dtype=torch.float32, device=device)

        def get_wasserstein_dist(data):
            """単一の特徴量行列に対するOT距離を計算する内部関数"""
            # Z-score化された波形の形状を維持しつつ、OT入力用の非負の確率分布に変換する (Shift & L1 Normalize)
            data_t = torch.tensor(data, dtype=torch.float32, device=device)
            data_min = torch.min(data_t, dim=1, keepdim=True).values
            data_pos = data_t - data_min + 1e-9  # 最小値を0にシフトし非負化
            data_dist = data_pos / torch.sum(
                data_pos, dim=1, keepdim=True
            )  # 総和1に正規化

            if method == "oneshot":
                # 警告: n_samples > 10000 などの場合、即座にVRAMが枯渇します
                A_exp = (
                    data_dist.unsqueeze(1)
                    .expand(n_samples, n_samples, n_steps)
                    .reshape(-1, n_steps)
                    .T
                )
                B_exp = (
                    data_dist.unsqueeze(0)
                    .expand(n_samples, n_samples, n_steps)
                    .reshape(-1, n_steps)
                    .T
                )
                w_dists = ot.sinkhorn2(
                    A_exp, B_exp, cost_matrix_t, reg, numItermax=1000
                )
                return w_dists.reshape(n_samples, n_samples)

            elif method == "batched":
                dist_matrix_t = torch.zeros(
                    (n_samples, n_samples), dtype=torch.float32, device=device
                )
                data_dist_T = data_dist.T
                for i in tqdm(range(n_samples), desc="Computing batched OT"):
                    dist_matrix_t[i, :] = ot.sinkhorn2(
                        data_dist_T[:, i],
                        data_dist_T,
                        cost_matrix_t,
                        reg,
                        numItermax=1000,
                    )
                return dist_matrix_t

            elif method == "batched_chunked":
                dist_matrix_t = torch.zeros(
                    (n_samples, n_samples), dtype=torch.float32, device=device
                )
                data_dist_T = data_dist.T

                # 計算時間を半減させる工夫: 距離行列は対称 (dist[i,j] == dist[j,i]) であるため、
                # jの計算範囲を i 以降 (上三角部分) に限定し、鏡合わせでコピーする。
                for i in tqdm(range(n_samples), desc="Computing batched OT"):
                    source_dist = data_dist_T[:, i]

                    # ターゲット側を chunk_step のチャンクに分割して計算し、VRAMを極小に抑える
                    chunk_step = (
                        target_chunk_step
                        if target_chunk_step is not None
                        else n_samples
                    )
                    for j_start in range(i, n_samples, chunk_step):
                        j_end = min(j_start + chunk_step, n_samples)
                        target_batch = data_dist_T[:, j_start:j_end]

                        # GPUでチャンク単位のOT計算を実行
                        batch_dists = ot.sinkhorn2(
                            source_dist,
                            target_batch,
                            cost_matrix_t,
                            reg,
                            numItermax=1000,
                        )

                        # 結果(1D配列)をCPUに転送し、上三角と下三角の両方に格納
                        dist_matrix_t[i, j_start:j_end] = batch_dists
                        dist_matrix_t[j_start:j_end, i] = batch_dists

                return dist_matrix_t

        # 各特徴量の距離行列を独立して計算し、加算する
        print("Computing Position distance matrix...")
        dist_total = get_wasserstein_dist(pos_data)

        num_features = 1
        if vel_data is not None:
            print("Computing Velocity distance matrix...")
            dist_total += get_wasserstein_dist(vel_data)
            num_features += 1

        if acc_data is not None:
            print("Computing Acceleration distance matrix...")
            dist_total += get_wasserstein_dist(acc_data)
            num_features += 1

        # 平均化して統合距離行列とする
        distance_matrix = dist_total.cpu().numpy() / num_features
        return distance_matrix

    def generate_umap_embedding(
        self,
        X,
        y=None,
        distance_matrix=None,
        enable_distance_matrix=True,
        metric="l1",
        n_neighbors=15,
        min_dist=0.1,
    ):
        """事前計算された距離行列から cuML の UMAP 空間を構築する。"""
        if enable_distance_matrix:
            if distance_matrix is None:
                raise ValueError(
                    "distance_matrix must be provided when enable_distance_matrix is True"
                )

            # N x N の距離行列から K近傍グラフを抽出
            # sorted_indices = np.argsort(distance_matrix, axis=1)
            # knn_indices = sorted_indices[:, 0:n_neighbors].astype(np.int64)
            # knn_dists = np.take_along_axis(distance_matrix, knn_indices, axis=1).astype(np.float32)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Extracting KNN graph on {device} for 100x speedup...")
            # CPUでのソートは極めて遅いため、GPU(PyTorch)の並列処理でKNNグラフ（インデックスと距離）を抽出する
            dist_tensor = torch.tensor(
                distance_matrix, dtype=torch.float32, device=device
            )
            knn_dists_t, knn_indices_t = torch.topk(
                dist_tensor, k=n_neighbors, dim=1, largest=False
            )

            # UMAPのトポロジー前提（自分自身を含める：0番目が距離0）を完全に満たしたまま、cuML用に変換
            knn_indices = knn_indices_t.cpu().numpy().astype(np.int64)
            knn_dists = knn_dists_t.cpu().numpy().astype(np.float32)

        # コンストラクタから precomputed_knn を削除
        reducer = umap.UMAP(
            n_epochs=200,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            precomputed_knn=(knn_indices, knn_dists)
            if distance_matrix is not None
            else None,
            init="spectral",
            random_state=self.random_state,
            verbose=True,
        )
        print(
            f"Generating cuML UMAP embedding based on precomputed distances with {n_neighbors} neighbors, min_dist={min_dist}..."
        )
        if np.isnan(X).any() or np.isinf(X).any():
            print("Warning: X contains NaN or Inf. Replacing with 0.")
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        # cuMLの仕様上、実データ X を渡す必要がある
        umap_embedding = reducer.fit_transform(X, y=y if y is not None else None)
        return umap_embedding

    def plot_trajectory_heatmap(
        self, x_norm, labels, title, filename, output_dir, z_clip=2.0, cmap="viridis"
    ):
        """
        時系列遺伝子軌跡のクラスタリング結果をヒートマップとして描画・保存する。

        Args:
            x_norm (np.ndarray): 標準化された時系列データ [n_genes, n_time_steps]
            labels (np.ndarray): クラスタラベル [n_genes]
            title (str): グラフのタイトル
            filename (str): 保存するファイル名
            output_dir (str): 保存先のディレクトリ
            z_clip (float): カラーマップのクリッピング範囲（デフォルト: -2.0 ~ 2.0）
            cmap (str): カラーマップ（デフォルト: 'viridis'）
        """
        # 1. ラベル順にソート（HDBSCANの -1 は先頭に来るため一番上に配置される）
        sort_idx = np.argsort(labels)
        x_sorted = x_norm[sort_idx]
        labels_sorted = labels[sort_idx]

        # 2. クラスタの境界インデックスを取得
        boundaries = np.where(np.diff(labels_sorted) != 0)[0]

        # 3. 描画設定
        plt.figure(figsize=(10, 8))

        # T(時間)軸の目盛りを10ステップ刻みにする設定
        n_time_steps = x_norm.shape[1]
        xticklabels = max(1, n_time_steps // 10)

        ax = sns.heatmap(
            x_sorted,
            cmap=cmap,
            vmin=-z_clip,
            vmax=z_clip,
            yticklabels=False,
            xticklabels=xticklabels,
            rasterized=True,  # 高速化と軽量化に必須
        )

        # 境界線を引く
        for b in boundaries:
            ax.axhline(b, color="white", lw=0.5)

        plt.xlabel(f"Time Steps (0 -> {n_time_steps})", fontsize=12)
        plt.ylabel(f"Genes (n={x_norm.shape[0]}, Sorted by Cluster)", fontsize=12)
        plt.title(title, fontsize=14)

        plt.tight_layout()

        # 4. 保存
        save_path = os.path.join(output_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    # def cluster_hdbscan(self, distance_matrix, min_cluster_size=5):
    #     """HDBSCANを用いた非パラメトリックな自動クラスタリング"""
    #     print(f"HDBSCAN clustering with min_cluster_size={min_cluster_size}")
    #     clusterer = hdbscan.HDBSCAN(
    #         min_cluster_size=min_cluster_size, metric="precomputed"
    #     )
    #     labels = clusterer.fit_predict(distance_matrix)
    #     n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    #     print(f"HDBSCAN found {n_clusters} clusters.")
    #     return labels, n_clusters

    def cluster_leiden(
        self,
        distance_matrix=None,
        X=None,
        n_neighbors=15,
        resolution=1.0,
        metric="precomputed",
    ):
        """グラフベース：クラスタ数自動決定、UMAP構造と一致"""
        print(
            f"Leiden clustering with n_neighbors={n_neighbors}, resolution={resolution}"
        )
        if metric == "precomputed" and distance_matrix is None:
            raise ValueError(
                "distance_matrix must be provided when metric is 'precomputed'"
            )
        knn_graph = kneighbors_graph(
            distance_matrix if metric == "precomputed" else X,
            n_neighbors=n_neighbors,
            mode="distance",
            metric=metric,
            include_self=False,
        )
        weights = np.exp(-knn_graph.data / np.median(knn_graph.data))
        knn_graph.data = weights
        sources, targets = knn_graph.nonzero()
        g = ig.Graph(edges=list(zip(sources, targets)), directed=False)
        g.es["weight"] = knn_graph.data
        partition = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights=g.es["weight"],
            resolution_parameter=resolution,
        )
        labels = np.array(partition.membership)
        print(f"Leiden found {len(set(labels))} clusters.")
        return labels, len(set(labels))

    def cluster_hdbscan(
        self, distance_matrix=None, X=None, min_cluster_size=5, metric="precomputed"
    ):
        """密度ベース：クラスタ数自動決定、ノイズ分離"""
        print(f"HDBSCAN clustering with min_cluster_size={min_cluster_size}")
        if metric == "precomputed" and distance_matrix is None:
            raise ValueError(
                "distance_matrix must be provided when metric is 'precomputed'"
            )

        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric=metric)
        labels = clusterer.fit_predict(
            distance_matrix if metric == "precomputed" else X
        )
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"HDBSCAN found {n_clusters} clusters.")
        return labels, n_clusters

    def cluster_spectral(self, distance_matrix, n_clusters=8):
        """固有値・スペクトルベース：非線形構造に有効 (事前のk指定)"""
        if distance_matrix is None:
            raise ValueError("Distance matrix must be computed first.")

        print(f"Spectral clustering with n_clusters={n_clusters}")
        affinity_matrix = np.exp(-distance_matrix / np.median(distance_matrix))
        spectral = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            random_state=self.random_state,
        )
        labels = spectral.fit_predict(affinity_matrix)
        print(f"Spectral found {len(set(labels))} clusters.")
        return labels, len(set(labels))

    from sklearn.cluster import AgglomerativeClustering

    def cluster_agglomerative(self, distance_matrix, n_clusters=8):
        """
        階層クラスタリング（Agglomerative Clustering）
        - metric='precomputed' を指定し、距離行列を直接入力する。
        - precomputedの場合、linkage='ward' は数学的に使用不可なため 'average' などを指定する。
        """
        if distance_matrix is None:
            raise ValueError("Distance matrix must be computed first.")

        agg_cluster = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage="average",  # 'ward' はユークリッド距離専用のためエラーになる
        )

        # 事前計算された距離行列をフィットさせる
        labels = agg_cluster.fit_predict(distance_matrix)

        return labels, n_clusters

    def cluster_kmeans(self, umap_embedding, n_clusters=8):
        """重心ベース：UMAP投影座標に対して実行するベースライン (事前のk指定)"""
        print(f"KMeans clustering with n_clusters={n_clusters}")
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state)
        labels = kmeans.fit_predict(umap_embedding)
        print(f"KMeans found {len(set(labels))} clusters.")
        return labels, len(set(labels))
