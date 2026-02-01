import cellxgene_census
import scanpy as sc
import pandas as pd

def fetch_brain_aging_data():
    print("Opening CELLxGENE Census...")
    
    # 最新の安定版Censusを開く
    with cellxgene_census.open_soma() as census:
        
        # 1. フィルタリング条件の定義
        # - 生物種: ヒト (Homo sapiens)
        # - 組織: 脳 (brain)
        # - 疾患: 正常 (normal) ※病気の変性を老化と混同しないため
        # - 細胞の種類: ニューロン (neuron) に限定する場合（オプション）
        
        # クエリ条件式 (SOMA query syntax)
        value_filter = (
            "tissue_general == 'brain' and "
            "disease == 'normal' and "
            "is_primary_data == True and " 
            "suspension_type == 'nucleus'"  # 死後脳は核(nucleus)解析が多いため
        )
        
        print("Querying metadata...")
        
        # 2. メタデータだけ先に取得して、年齢分布を確認（オプション）
        # 実際にはデータ量が膨大なため、ここでは代表として「海馬(hippocampus)」に絞る例を示します。
        # 全脳を取得するとメモリ不足になる可能性が高いため、領域を絞るのがコツです。
        
        value_filter_hip = value_filter + " and tissue == 'hippocampus'"
        
        print(f"Fetching data with filter: {value_filter_hip}")
        
        # 3. データの取得 (AnnData形式)
        # var_names (遺伝子) は学習に必要なため全取得、obs (細胞) はフィルタリング
        adata = cellxgene_census.get_anndata(
            census = census,
            organism = "Homo sapiens",
            var_value_filter = "feature_id in", # テスト用にDCX, NEUROD1, MKI67のみ取得する場合
            # ※ 本番解析では var_value_filter を外して全遺伝子を取得してください
            obs_value_filter = value_filter_hip,
            column_names = {"obs": ["donor_id", "development_stage", "cell_type", "sex", "tissue"]}
        )
        
        print(f"Retrieved {adata.n_obs} cells.")
        return adata

# --- メイン処理 ---
if __name__ == "__main__":
    # 注: 全遺伝子を取得する場合はメモリを大量(>16GB)に消費します。
    # フィージビリティ確認では遺伝子を絞るか、細胞数をダウンサンプリングすることを推奨します。
    
    # テスト実行（遺伝子を絞った状態）
    adata = fetch_brain_aging_data()
    
    # 年齢（development_stage）の中身を確認
    print("\nAge distribution:")
    print(adata.obs["development_stage"].value_counts())
    
    # データを保存
    adata.write("cellxgene_hippocampus_sample.h5ad")
    print("\nSaved to 'cellxgene_hippocampus_sample.h5ad'")
