# script_03_rna_velocity.py
# 目的: scVeloを用いた転写ダイナミクスと将来状態の予測

import scvelo as scv
import scanpy as sc

def run_velocity_analysis(adata_path):
    # 1. データの読み込み（Spliced/Unsplicedカウントが含まれているloomファイル等が必要）
    # ここではデモとしてscvelo内蔵データを使用
    print("Loading data for velocity analysis...")
    adata = scv.datasets.pancreas() # デモ用: 皮質データの代わりに膵臓データを使用
    
    # 2. 前処理
    scv.pp.filter_and_normalize(adata, min_shared_counts=20, n_top_genes=2000)
    scv.pp.moments(adata, n_pcs=30, n_neighbors=30)
    
    # 3. Dynamical ModelによるVelocity推定
    # 定常状態を仮定しない動的モデルを使用
    print("Running dynamical velocity model...")
    scv.tl.recover_dynamics(adata)
    scv.tl.velocity(adata, mode='dynamical')
    
    # 4. 検定と可視化
    scv.tl.velocity_graph(adata)
    
    # 可塑性関連遺伝子のPhase Portraitを描画
    # BDNF等の遺伝子がデータにある場合
    target_genes = ['Pcna'] # デモ用遺伝子
    scv.pl.velocity(adata, target_genes, save='_velocity_genes.png')
    
    # ストリームラインプロット（分化・変化の流れを可視化）
    scv.pl.velocity_embedding_stream(adata, basis='umap', save='_velocity_stream.png')
    
    # 5. Latent Timeの計算（生物学的年齢とは異なる、転写プログラム上の進行度）
    scv.tl.latent_time(adata)
    scv.pl.scatter(adata, color='latent_time', color_map='gnuplot', save='_latent_time.png')

    return adata

if __name__ == "__main__":
    # 実際の運用では、loomファイルを指定して実行
    # run_velocity_analysis("path/to/cortex.loom")
    run_velocity_analysis("demo")
    print("Step 3 Completed: Velocity analysis finished.")
