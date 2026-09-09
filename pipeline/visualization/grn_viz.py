from __future__ import annotations

import os
import warnings
import logging
import re
import pickle
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from scipy.ndimage import gaussian_filter1d
from matplotlib.collections import LineCollection

logger = logging.getLogger(__name__)


def plot_kinematic_pathways(
    go_res_df, adata_train, mean_pred_x, t_plot, out_dir, top_n=5
) -> None:
    """Lifelong Kinematics of Key Biological Pathways."""
    if go_res_df is None or go_res_df.empty:
        return

    # Genesカラムの特定（"Gene_set"はデータベース名なので除外）
    if "Genes" in go_res_df.columns:
        genes_col = "Genes"
    elif "genes" in go_res_df.columns:
        genes_col = "genes"
    else:
        possible_cols = [
            c
            for c in go_res_df.columns
            if "gene" in c.lower() and "set" not in c.lower()
        ]
        if not possible_cols:
            return
        genes_col = possible_cols[0]

    # Adjusted P-valueでソートして上位を取得
    p_col = "Adjusted P-value" if "Adjusted P-value" in go_res_df.columns else "P-value"
    if p_col in go_res_df.columns:
        go_res_df = go_res_df.sort_values(p_col)
    top_terms = go_res_df.head(top_n)

    # 時間ステップごとの速度計算 (dz/dt ではなく dx/dt)
    dt = np.diff(t_plot)
    velocity = np.abs(np.diff(mean_pred_x, axis=0)) / dt[:, None]  # [99, n_genes]

    plt.figure(figsize=(12, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, top_n))

    for idx, (_, row) in enumerate(top_terms.iterrows()):
        term = str(row.get("Term", f"Term {idx}"))
        if len(term) > 40:
            term = term[:37] + "..."

        raw_genes = row.get(genes_col, "")
        if isinstance(raw_genes, str):
            # ';' や ',' など複数の区切り文字に対応し、余計な空白を削除
            genes = [g.strip() for g in re.split(r"[;,]", raw_genes) if g.strip()]
        else:
            genes = list(raw_genes)
        # 該当経路の遺伝子インデックスを取得
        gene_indices = [
            adata_train.var_names.get_loc(g)
            for g in genes
            if g in adata_train.var_names
        ]
        if not gene_indices:
            continue

        # その経路に属する遺伝子の平均速度を計算し、スムージング
        term_velocity = velocity[:, gene_indices].mean(axis=1)
        smoothed_v = gaussian_filter1d(term_velocity, sigma=2)

        plt.plot(t_plot[:-1], smoothed_v, label=term, color=colors[idx], linewidth=3)

    plt.title(
        "Lifelong Kinematics of Key Biological Pathways", fontsize=16, fontweight="bold"
    )
    plt.xlabel("Age", fontsize=12)
    plt.ylabel("Pathway Activation Velocity ($||dx/dt||$)", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "kinematic_pathways_velocity.png"), dpi=300)
    plt.close()


def plot_grn_phase_portraits(
    network_df, adata_train, mean_pred_x, t_plot, out_dir, top_n_hubs=4
) -> None:
    """[Plot 2] Phase portrait of Hub vs Targets over time."""
    if network_df is None or network_df.empty:
        return

    # ネットワークからハブ遺伝子を特定 (出次数が高い順)
    G = nx.from_pandas_edgelist(
        network_df, source="TF", target="target", create_using=nx.DiGraph()
    )
    out_deg = nx.out_degree_centrality(G)
    top_hubs = [
        n
        for n, _ in sorted(out_deg.items(), key=lambda x: x[1], reverse=True)[
            :top_n_hubs
        ]
    ]
    top_hubs = [h for h in top_hubs if h in adata_train.var_names]

    if not top_hubs:
        return

    fig, axes = plt.subplots(1, len(top_hubs), figsize=(5 * len(top_hubs), 5))
    if len(top_hubs) == 1:
        axes = [axes]

    for ax, hub in zip(axes, top_hubs):
        hub_idx = adata_train.var_names.get_loc(hub)
        hub_traj = mean_pred_x[:, hub_idx]

        # ターゲット遺伝子の平均軌跡を取得
        targets = list(G.successors(hub))
        target_indices = [
            adata_train.var_names.get_loc(t)
            for t in targets
            if t in adata_train.var_names
        ]
        if not target_indices:
            ax.axis("off")
            continue
        targets_traj = mean_pred_x[:, target_indices].mean(axis=1)

        # 軌跡をカラーグラデーション(年齢)で描画
        points = np.array([hub_traj, targets_traj]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        norm = plt.Normalize(t_plot.min(), t_plot.max())
        lc = LineCollection(segments, cmap="viridis", norm=norm, alpha=0.8, linewidth=3)
        lc.set_array(t_plot)
        line = ax.add_collection(lc)

        # スタート(0歳)とエンド(80歳)のマーカー
        ax.scatter(
            hub_traj[0],
            targets_traj[0],
            color="green",
            marker="o",
            s=100,
            label="Start (Young)",
            zorder=5,
        )
        ax.scatter(
            hub_traj[-1],
            targets_traj[-1],
            color="red",
            marker="X",
            s=100,
            label="End (Old)",
            zorder=5,
        )

        # 描画範囲の自動調整
        margin_x = (hub_traj.max() - hub_traj.min()) * 0.1
        margin_y = (targets_traj.max() - targets_traj.min()) * 0.1
        ax.set_xlim(hub_traj.min() - margin_x, hub_traj.max() + margin_x)
        ax.set_ylim(targets_traj.min() - margin_y, targets_traj.max() + margin_y)

        ax.set_title(f"Phase Portrait: {hub} → Targets", fontweight="bold")
        ax.set_xlabel(f"{hub} Expression (TF)")
        ax.set_ylabel(f"Mean Targets Expression (n={len(target_indices)})")
        ax.grid(True, alpha=0.3)
        if ax == axes[0]:
            ax.legend()

    # 年齢カラーバーの追加
    cbar = fig.colorbar(
        line, ax=axes.ravel().tolist(), orientation="vertical", shrink=0.8
    )
    cbar.set_label("Age")

    plt.savefig(
        os.path.join(out_dir, "grn_phase_portraits.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_grn_top_hubs_table(
    top_hubs: list[tuple[str, float]], out_dir: str, fname: str = "grn_top_hubs.txt"
) -> None:
    """Save a simple text table and PNG visualization of top hubs.

    top_hubs: list of (TF, centrality)
    """
    os.makedirs(out_dir, exist_ok=True)
    txt_path = os.path.join(out_dir, fname)
    try:
        with open(txt_path, "w", encoding="utf-8") as fh:
            fh.write("TF\tCentrality\n")
            for tf, c in top_hubs:
                fh.write(f"{tf}\t{c}\n")
    except Exception as e:
        warnings.warn(f"Failed to write top hubs text: {e}")

    # Simple bar plot
    try:
        df = pd.DataFrame(top_hubs, columns=["TF", "Centrality"]).set_index("TF")
        ax = df.plot.barh(figsize=(6, max(3, len(df) * 0.4)))
        ax.set_xlabel("Out-degree centrality")
        plt.tight_layout()
        png_path = os.path.join(out_dir, fname.replace(".txt", ".png"))
        plt.savefig(png_path, dpi=300)
        plt.close()
    except Exception as e:
        warnings.warn(f"Failed to draw top hubs barplot: {e}")


def plot_grn_top_hub_subnetwork(
    graph_path: Optional[str],
    network_df: Optional[pd.DataFrame],
    out_dir: str,
    top_n: int = 30,
) -> None:
    """Plot subnetwork around top hubs. Accepts either a pkl graph_path or a filtered network_df.

    network_df expected columns: ['TF','target','importance']
    """
    os.makedirs(out_dir, exist_ok=True)
    G = None
    try:
        if graph_path and os.path.exists(graph_path):
            with open(graph_path, "rb") as f:
                G = pickle.load(f)
        elif network_df is not None:
            G = nx.from_pandas_edgelist(
                network_df,
                source="TF",
                target="target",
                edge_attr=["importance"],
                create_using=nx.DiGraph(),
            )
    except Exception as e:
        warnings.warn(f"Failed to load network for visualization: {e}")
        return

    if G is None or G.number_of_nodes() == 0:
        warnings.warn("GRN graph empty; skipping visualization")
        return

    try:
        out_deg = nx.out_degree_centrality(G)
        top = sorted(out_deg.items(), key=lambda x: x[1], reverse=True)[:top_n]
        top_nodes = [n for n, _ in top]

        sub_nodes = set(top_nodes)
        for n in top_nodes:
            successors = list(G.successors(n))
            # 【改良】描画するターゲット数を絞り込む (20 -> 10)
            if len(successors) > 10:
                successors = sorted(
                    successors, key=lambda x: G[n][x].get("importance", 0), reverse=True
                )[:10]
            sub_nodes.update(successors)

        G_sub = G.subgraph(list(sub_nodes)).copy()

        plt.figure(figsize=(14, 14))
        # 【改良】spring_layout ではなく kamada_kawai_layout を使用（距離に基づく綺麗な配置）
        pos = nx.kamada_kawai_layout(G_sub)

        # ノードの重要度（次数）でサイズを決定
        node_sizes = [3000 * out_deg.get(n, 0.01) + 200 for n in G_sub.nodes()]

        # 【提案】ここに前回の TV Score や Peak Age をマッピングすると非常に強力です
        # 今回は暫定的にハブとターゲットで色を分けます
        node_colors = [
            "#ff7f0e" if n in top_nodes else "#1f77b4" for n in G_sub.nodes()
        ]

        nx.draw_networkx_nodes(
            G_sub,
            pos,
            node_color=node_colors,
            node_size=node_sizes,
            alpha=0.85,
            edgecolors="white",
            linewidths=1.5,
        )

        # エッジの太さを重要度（importance）に連動
        edge_weights = [
            G_sub[u][v].get("importance", 1.0) * 2 for u, v in G_sub.edges()
        ]
        nx.draw_networkx_edges(
            G_sub,
            pos,
            alpha=0.3,
            edge_color="gray",
            arrows=True,
            arrowsize=15,
            width=edge_weights,
        )

        # 【改良】ラベルを見やすく白背景付きに
        nx.draw_networkx_labels(
            G_sub,
            pos,
            font_size=9,
            font_family="sans-serif",
            font_weight="bold",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1.0),
        )

        plt.title("Top Hub Subnetwork (GRN)", fontsize=16, fontweight="bold", pad=20)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(
            os.path.join(out_dir, "grn_top_hub_subnetwork.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    except Exception as e:
        warnings.warn(f"Failed to draw GRN subnetwork: {e}")


def plot_enrichment_map(
    enrich_res_df: pd.DataFrame,
    out_dir: str,
    fname: str = "gsea_enrichment_map.png",
    top_n: int = 30,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    if enrich_res_df is None or enrich_res_df.empty:
        return

    possible_cols = [
        c
        for c in enrich_res_df.columns
        if c.lower() in ("genes", "gene_set", "geneset")
    ]
    genes_col = possible_cols[0] if possible_cols else None
    if not genes_col:
        return

    def _plot_map(df: pd.DataFrame, suffix: str, is_filtered: bool):
        term_sets, term_pvals = {}, {}
        p_col = "Adjusted P-value" if "Adjusted P-value" in df.columns else "P-value"

        for idx, row in df.iterrows():
            term = str(row.get("Term", row.get("term", idx)))
            # 【改良】文字数をさらに短く切り詰め、改行を入れて重なりを防ぐ
            if is_filtered and len(term) > 35:
                term = term[:32] + "..."
            if len(term) > 20:
                term = term.replace(" ", "\n", 1)  # 最初の空白で改行

            raw = row.get(genes_col)
            s = (
                set([g.strip() for g in raw.split(",") if g.strip()])
                if isinstance(raw, str)
                else set(raw)
                if isinstance(raw, (list, tuple, set))
                else set()
            )

            if s:
                term_sets[term] = s
                term_pvals[term] = row.get(p_col, 0.05)

        G = nx.Graph()
        for t, s in term_sets.items():
            logp = -np.log10(term_pvals[t] + 1e-12)
            G.add_node(t, size=len(s), logp=logp)

        terms = list(term_sets.keys())
        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                inter = len(term_sets[terms[i]] & term_sets[terms[j]])
                union = len(term_sets[terms[i]] | term_sets[terms[j]])
                if union == 0:
                    continue
                jacc = inter / union

                # 【改良】Jaccard係数の閾値を上げて無駄なエッジを消す（0.1 -> 0.25）
                if jacc > 0.25:
                    G.add_edge(terms[i], terms[j], weight=jacc)

        if G.number_of_nodes() == 0:
            return

        plt.figure(figsize=(14, 14))
        # 【改良】反発力 k を動的に計算し、ノード同士を強く引き離す
        k_val = 2.0 / np.sqrt(G.number_of_nodes())
        pos = nx.spring_layout(G, k=k_val, iterations=100, seed=42)

        node_sizes = [
            G.nodes[n].get("size", 10) * (30 if is_filtered else 15) for n in G.nodes()
        ]
        node_colors = [G.nodes[n].get("logp", 0) for n in G.nodes()]
        weights = [d.get("weight", 0.1) * 5 for _, _, d in G.edges(data=True)]

        nodes = nx.draw_networkx_nodes(
            G,
            pos,
            node_size=node_sizes,
            node_color=node_colors,
            cmap=plt.cm.YlOrRd,
            alpha=0.9,
            edgecolors="white",
        )
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.4, edge_color="gray")

        # ラベルの描画
        nx.draw_networkx_labels(
            G,
            pos,
            font_size=10 if is_filtered else 8,
            font_family="sans-serif",
            bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=0.5),
        )

        if is_filtered:
            plt.colorbar(nodes, label="-log10(Adjusted P-value)", shrink=0.7)
        plt.title(
            f"Enrichment Map {'(Top Terms)' if is_filtered else '(Full)'}",
            fontweight="bold",
            pad=20,
        )
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(
            os.path.join(out_dir, fname.replace(".png", f"_{suffix}.png")),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    _plot_map(enrich_res_df, "full", is_filtered=False)

    df_filtered = enrich_res_df.copy()
    p_col = (
        "Adjusted P-value" if "Adjusted P-value" in df_filtered.columns else "P-value"
    )
    if p_col in df_filtered.columns:
        df_filtered = df_filtered.sort_values(p_col).head(top_n)
    _plot_map(df_filtered, "filtered", is_filtered=True)


def plot_go_summary_barplot(
    enrich_res_df: pd.DataFrame,
    out_dir: str,
    fname: str = "go_enrichment_summary.png",
    top_n: int = 30,
) -> None:
    """Simple bar plot of top enrichment terms."""
    os.makedirs(out_dir, exist_ok=True)
    if enrich_res_df is None or enrich_res_df.empty:
        return

    try:
        df = enrich_res_df.copy()
        p_col = "Adjusted P-value" if "Adjusted P-value" in df.columns else "P-value"
        df["-log10p"] = -np.log10(df[p_col] + 1e-12)
        df = df.sort_values("-log10p", ascending=True).tail(top_n)

        plt.figure(figsize=(10, 8))
        plt.barh(df["Term"], df["-log10p"], color="skyblue")
        plt.xlabel("-log10(Adjusted P-value)")
        plt.title(f"Top {top_n} Enriched Terms")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=300, bbox_inches="tight")
        plt.close()
    except Exception as e:
        warnings.warn(f"Failed to draw GO summary barplot: {e}")
