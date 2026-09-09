# script_02_plasticity_analysis.py
# 目的: 可塑性関連遺伝子セットに基づくスコアリングと、年齢依存的変化の解析

import scanpy as sc
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# 1. データのロード
adata = sc.read("./data/processed/sc_cortex_processed.h5ad")

# 2. 可塑性関連遺伝子セットの定義 (Literature-based)
# 参考文献 等から選定
PLASTICITY_GENES = {
    'Synaptic_Plasticity': [],
    'Immediate_Early_Genes': [],
    'Inhibitory_Plasticity': [],
    'Neurogenesis': []
}

def calculate_plasticity_scores(adata, gene_sets):
    print("Calculating plasticity scores...")
    for pathway, genes in gene_sets.items():
        # データセットに存在する遺伝子のみをフィルタリング
        valid_genes = [g for g in genes if g in adata.var_names]
        if valid_genes:
            # scanpyのscore_genes機能を使用（対照群と比較したスコア化）
            sc.tl.score_genes(adata, gene_list=valid_genes, score_name=f'score_{pathway}')
        else:
            print(f"Warning: No valid genes found for {pathway}")
    return adata

# 3. 擬似年齢（Pseudo-age）または実年齢との相関解析
# 実際のデータには 'age' カラムが含まれていると仮定
def analyze_age_correlations(adata):
    print("Analyzing age-dependent trajectories...")
    
    # デモ用にランダムな年齢データを生成
    if 'age' not in adata.obs:
        np.random.seed(42)
        adata.obs['age'] = np.random.randint(0, 80, size=adata.n_obs)
    
    results = {}
    score_cols = [col for col in adata.obs.columns if col.startswith('score_')]
    
    for score in score_cols:
        # 細胞タイプごとに解析
        # cell_typeカラムがあると仮定
        if 'cell_type' not in adata.obs:
            adata.obs['cell_type'] = 'Neuron_General'
            
        for ctype in adata.obs['cell_type'].unique():
            subset = adata[adata.obs['cell_type'] == ctype]
            corr, pval = spearmanr(subset.obs['age'], subset.obs[score])
            results.append({
                'Cell_Type': ctype,
                'Pathway': score,
                'Correlation': corr,
                'P_Value': pval
            })
            
    return pd.DataFrame(results)

if __name__ == "__main__":
    adata = calculate_plasticity_scores(adata, PLASTICITY_GENES)
    
    results_df = analyze_age_correlations(adata)
    print("Analysis Results (Top 5):")
    print(results_df.head())
    
    # 4. 可視化
    sc.pl.scatter(adata, x='age', y='score_Synaptic_Plasticity', color='cell_type', save='_plasticity_age.png')
    
    # 結果の保存
    results_df.to_csv("./data/processed/plasticity_aging_correlations.csv")
    print("Step 2 Completed: Plasticity analysis finished.")
