# script_01_data_ingestion.py
# 目的: BrainSpanおよびscRNA-seqデータの取得、QC、AnnDataオブジェクトへの変換

import scanpy as sc
import pandas as pd
import numpy as np
import os
import urllib.request
from scipy import sparse

# 1. 環境設定とディレクトリ作成
DATA_DIR = "./data/raw"
PROCESSED_DIR = "./data/processed"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# 2. BrainSpanデータのダウンロード (例: Developmental Transcriptome)
# 実際のURLはBrainSpan公式サイトのAPIエンドポイントを使用
def download_brainspan():
    url = "http://www.brainspan.org/api/v2/well_known_file_download/267666525"
    target_path = os.path.join(DATA_DIR, "brainspan_expression.csv")
    if not os.path.exists(target_path):
        print("Downloading BrainSpan data...")
        # urllib.request.urlretrieve(url, target_path) # 実実行時はコメントアウト解除
        print("Download dummy completed.") # デモ用
    return target_path

# 3. シングルセルデータのロード (例: Scanpy内蔵のpbmc3kをデモとして使用し、本来はBICCNデータを使用)
def load_sc_data():
    print("Loading single-cell reference data...")
    # 実際には: adata = sc.read_h5ad('path/to/human_cortex_sc.h5ad')
    adata = sc.datasets.pbmc3k() # デモ用プレースホルダー
    adata.var_names_make_unique()
    return adata

# 4. 品質管理 (QC) と正規化
def preprocess_data(adata):
    print("Preprocessing data...")
    # ミトコンドリア遺伝子の割合計算
    adata.var['mt'] = adata.var_names.str.startswith('MT-')
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)

    # フィルタリング
    adata = adata[adata.obs.n_genes_by_counts < 2500, :]
    adata = adata[adata.obs.pct_counts_mt < 5, :]

    # 正規化と対数変換
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    
    # 高変動遺伝子(HVG)の抽出
    sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
    adata = adata[:, adata.var.highly_variable]
    
    return adata

if __name__ == "__main__":
    # BrainSpanデータのロード（Pandas DataFrameとして）
    bs_path = download_brainspan()
    # df_bs = pd.read_csv(bs_path) # 実データがある場合
    
    # シングルセルデータの処理
    adata = load_sc_data()
    adata_processed = preprocess_data(adata)
    
    # 保存
    adata_processed.write(os.path.join(PROCESSED_DIR, "sc_cortex_processed.h5ad"))
    print("Step 1 Completed: Data ingestion and preprocessing finished.")
