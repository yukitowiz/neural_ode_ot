import pandas as pd
import scanpy as sc
import anndata as ad
import numpy as np
import os

def load_brainspan(data_dir):
    print("Loading BrainSpan data...")
    
    # --- 1. メタデータの読み込み ---
    # 行（遺伝子）のメタデータ
    rows = pd.read_csv(os.path.join(data_dir, "rows_metadata.csv"))
    # 列（サンプル）のメタデータ
    cols = pd.read_csv(os.path.join(data_dir, "columns_metadata.csv"))
    
    # --- 2. 発現行列の読み込み ---
    # BrainSpanのmatrixはヘッダーがなく、1列目がrow_numになっていることが多い
    expr_path = os.path.join(data_dir, "expression_matrix.csv")
    
    # header=None: ヘッダーなしとして読み込む
    # index_col=0: 1列目(row_num)をインデックスにする
    expr = pd.read_csv(expr_path, header=None, index_col=0)
    
    # --- 3. データの紐付けと整形 ---
    
    # A. 遺伝子IDの付与（行方向）
    # rows_metadataの 'row_num' をキーにして 'gene_symbol' を取得
    # 注意: rows_metadata の並び順と matrix の行順が一致していると仮定するが、
    # 安全のため row_num でマージまたは再インデックスする
    
    # row_num をインデックスに設定して、matrixのインデックスと合わせる
    rows = rows.set_index("row_num")
    
    # matrixのインデックス(row_num)に対応する遺伝子シンボルを割り当て
    # 欠損値がある場合は Ensembl ID などで埋める処理を入れても良い
    gene_names = rows.loc[expr.index, "gene_symbol"]
    expr.index = gene_names
    
    # B. サンプルIDの付与（列方向）
    # cols_metadata の 'column_num' が matrix の列番号に対応する
    cols = cols.set_index("column_num")
    
    # matrixの列名は読み込み時に 1, 2,... となっているはずなので、
    # これを cols メタデータの情報で置き換える
    # (BrainSpanのmatrixの列は1から始まるcolumn_numに対応している)
    expr.columns = cols.index 
    
    # 転置して (サンプル x 遺伝子) の形にする
    expr = expr.T
    
    # --- 4. AnnDataの作成 ---
    # obs (サンプルメタデータ) を準備
    obs = cols.loc[expr.index] # インデックス（column_num）で整合させる
    obs["dataset"] = "BrainSpan"
    
    # 年齢変換ロジック
    def parse_age(age_str):
        try:
            if "pcw" in age_str: return -0.5 
            if "mos" in age_str: return float(age_str.replace(" mos", "")) / 12
            if "yrs" in age_str: return float(age_str.replace(" yrs", ""))
        except ValueError:
            pass
        return 0.0

    obs["age_numerical"] = obs["age"].apply(parse_age)
    
    # インデックスをユニークなID（例えば donor_id + structure_acronym + age）にしておくと便利
    # ここでは単純にユニーク文字列を生成
    obs.index = obs["donor_id"].astype(str) + "_" + obs["structure_acronym"] + "_" + obs["age"] + "_" + obs.index.astype(str)
    
    # AnnData生成
    adata = sc.AnnData(X=expr.values, obs=obs, var=pd.DataFrame(index=expr.columns))
    
    # 【重要】遺伝子名の重複を解消する
    # 重複がある場合、'GeneA', 'GeneA-1', 'GeneA-2' のようにリネームされる
    adata.var_names_make_unique(join='-')
    adata.var_names_make_unique(join='-')

    return adata

# def load_gtex(gtex_expr_path, metadata_path):
#     print("Loading GTEx data...")
    
#     # --- 1. 発現データの読み込み ---
#     # 最初の2行（ヘッダー情報）をスキップ
#     # index_col=1 ('Description' = Gene Symbol) をインデックスに使用
#     df = pd.read_csv(gtex_expr_path, sep="\t", skiprows=2, index_col=1)
#     df = df.drop(columns=["Name"]) # Ensembl ID列を削除
    
#     # 転置 (行:サンプル, 列:遺伝子)
#     expr = df.T
    
#     # --- 2. メタデータの読み込みと加工 ---
#     print(f"Loading metadata from {metadata_path}...")
#     try:
#         meta_df = pd.read_csv(metadata_path, sep="\t")
#     except FileNotFoundError:
#         print(f"Error: Metadata file not found at {metadata_path}")
#         return None

#     # Subject ID (GTEX-XXXX) をインデックスにする
#     meta_df = meta_df.set_index("SUBJID")

#     # 年齢の範囲文字列（'20-29'）を数値（中央値）に変換する関数
#     def parse_age_range(age_str):
#         try:
#             # '20-29' -> [1, 2] -> 平均 24.5
#             start, end = map(int, age_str.split('-'))
#             return (start + end) / 2.0
#         except ValueError:
#             return np.nan 

#     # 'AGE'列を数値化して新しい列を作成
#     meta_df["age_numerical"] = meta_df["AGE"].apply(parse_age_range)
    
#     # --- 3. 発現データとメタデータの紐付け ---
#     # 発現データのSample ID (GTEX-1117F-0003...) から Subject ID (GTEX-1117F) を抽出
#     sample_ids = expr.index
#     # ハイフンで分割して最初の2要素を結合 (例: GTEX-1117F)
#     subject_ids_from_samples = ["-".join(x.split("-")[:2]) for x in sample_ids]
    
#     # AnnData用のobs（細胞/サンプル属性）を作成
#     obs = pd.DataFrame(index=sample_ids)
#     obs["dataset"] = "GTEx"
#     obs["subject_id"] = subject_ids_from_samples
    
#     # Subject IDをキーにして、年齢をマッピング
#     # mapにはDataFrameではなく、特定のSeries (列) を渡す必要があります
#     obs["age_numerical"] = obs["subject_id"].map(meta_df["age_numerical"])
    
#     # 性別 (1=Male, 2=Female) もマッピング
#     # map(meta_df) で性別の列を指定します
#     # obs["sex"] = obs["subject_id"].map(meta_df["SEX"]).map({1: 'Male', 2: 'Female'})
#     obs["sex"] = obs["subject_id"].map(meta_df["SEX"])

#     # 年齢が欠損している場合の処理（平均値で埋める）
#     if obs["age_numerical"].isna().any():
#         n_missing = obs['age_numerical'].isna().sum()
#         print(f"Warning: {n_missing} samples missing age. Filling with mean.")
#         obs["age_numerical"] = obs["age_numerical"].fillna(obs["age_numerical"].mean())

#     adata = sc.AnnData(X=expr.values, obs=obs, var=pd.DataFrame(index=expr.columns))
    
#     # 【重要】遺伝子名の重複を解消する
#     adata.var_names_make_unique(join='-')
#     adata.var_names_make_unique(join='-')

#     return adata

def load_gtex(gtex_expr_path, sample_meta_path, subject_meta_path):
    """
    GTExデータを読み込み、組織・年齢・性別を統合したAnnDataを作成する。
    """
    print("Loading GTEx data...")
    
    # 1. 発現データの読み込み (GCT形式)
    # index_col=1 ('Description' = Gene Symbol) を使用
    df = pd.read_csv(gtex_expr_path, sep="\t", skiprows=2, index_col=1)
    df = df.drop(columns=["Name"])  # Ensembl ID列を削除
    expr = df.T  # 転置 (Samples x Genes)
    
    # 2. メタデータの読み込み (Sample=組織情報, Subject=個人属性)
    print("Loading metadata...")
    # サンプル属性 (SAMPIDキー)
    sample_meta = pd.read_csv(sample_meta_path, sep="\t", index_col="SAMPID")
    # サブジェクト属性 (SUBJIDキー)
    subject_meta = pd.read_csv(subject_meta_path, sep="\t", index_col="SUBJID")

    # 3. obs（サンプル属性）の構築
    sample_ids = expr.index
    obs = pd.DataFrame(index=sample_ids)
    
    # サンプルIDからSubject IDを抽出 (例: GTEX-1117F)
    obs["subject_id"] = ["-".join(x.split("-")[:2]) for x in sample_ids]
    
    # --- 組織情報のマッピング (SampleAttributesより) ---
    # 発現データのIDがメタデータに存在する場合のみマッピング
    obs["tissue"] = obs.index.map(sample_meta["SMTS"])
    obs["tissue_detail"] = obs.index.map(sample_meta["SMTSD"])
    
    # --- 個人属性のマッピング (SubjectPhenotypesより) ---
    obs["age_range"] = obs["subject_id"].map(subject_meta["AGE"])
    obs["sex"] = obs["subject_id"].map(subject_meta["SEX"]).map({1: 'Male', 2: 'Female'})

    # 年齢の数値化 (中央値)
    def parse_age(age_str):
        try:
            start, end = map(int, str(age_str).split('-'))
            return (start + end) / 2.0
        except ValueError: return np.nan
    obs["age_numerical"] = obs["age_range"].apply(parse_age)

    # 4. AnnDataの作成 (ご指定の形式)
    # Xには値を、obsには構築したメタデータを、varには遺伝子名をインデックスにしたDFを渡す
    adata = sc.AnnData(
        X=expr.values, 
        obs=obs, 
        var=pd.DataFrame(index=expr.columns)
    )
    
    # 重複遺伝子名の処理
    adata.var_names_make_unique(join='-')
    adata.var_names_make_unique(join='-')

    print(f"Loaded AnnData with {adata.n_obs} samples and {adata.n_vars} genes.")
    return adata

def filter_adata_by_tissue(adata, target_tissues, use_detail=False, copy=True):
    """
    AnnDataオブジェクトから特定の組織を抽出する
    
    Args:
        adata (sc.AnnData): 全組織が含まれた AnnData
        target_tissues (str or list): 抽出したい組織名（例: "Liver", ["Brain", "Heart"]）
        use_detail (bool): Trueなら詳細部位(SMTSD)、Falseなら大分類(SMTS)で検索
        copy (bool): Trueなら新しいオブジェクトとしてコピーを返す（推奨）
        
    Returns:
        sc.AnnData: フィルタリング後の AnnData
    """
    # 検索対象のカラムを選択
    obs_col = "tissue_detail" if use_detail else "tissue"
    
    if obs_col not in adata.obs.columns:
        raise KeyError(f"adata.obs に '{obs_col}' 列が見つかりません。load_gtex で正しく付与されているか確認してください。")

    # ターゲットをリスト形式に統一
    if isinstance(target_tissues, str):
        target_tissues = [target_tissues]

    # フィルタリングの実行
    # isin を使うことで、リストに含まれるいずれかの組織に一致する行を抽出
    adata_sub = adata[adata.obs[obs_col].isin(target_tissues)]
    
    if adata_sub.n_obs == 0:
        print(f"Warning: 指定された組織 '{target_tissues}' はデータ内に存在しません。")
        print(f"利用可能な組織例: {adata.obs[obs_col].unique()[:5]}")
        return None

    if copy:
        adata_sub = adata_sub.copy()
        
    print(f"Filtered: {adata_sub.n_obs} samples remain ({', '.join(target_tissues)}).")
    return adata_sub

# --- メイン処理 ---

# ファイルパスの設定（実際のファイル名に合わせてください）
# wget https://storage.googleapis.com/adult-gtex/annotations/v8/metadata-files/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt
GTEX_EXPR_FILE = "GTEx/data/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"
GTEX_SAMPLE_META_FILE = "GTEx/data/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
GTEX_META_FILE = "GTEx/data/GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt"
BRAINSPAN_DIR = "BrainSpan_Analysis/genes_matrix_csv"

# 1. データの読み込み
adata_bs = load_brainspan(BRAINSPAN_DIR)
adata_gtex = load_gtex(GTEX_EXPR_FILE, GTEX_SAMPLE_META_FILE, GTEX_META_FILE)

def compute_embeddings_and_save(adata, filename):
    print(f"Computing embeddings for {filename}...")
    tmp = adata.copy()
    sc.pp.log1p(tmp)
    try:
        sc.pp.highly_variable_genes(tmp, n_top_genes=2000)
        tmp = tmp[:, tmp.var.highly_variable]
    except Exception as e:
        print(f"Skipping HVG selection for {filename}: {e}")
    
    sc.tl.pca(tmp, svd_solver='arpack')
    sc.pp.neighbors(tmp, n_neighbors=10, n_pcs=40)
    sc.tl.umap(tmp)
    
    adata.obsm['X_pca'] = tmp.obsm['X_pca']
    adata.obsm['X_umap'] = tmp.obsm['X_umap']
    
    adata.write(filename)
    print(f"Saved {filename} with UMAP layout.")

compute_embeddings_and_save(adata_bs, "brainspan.h5ad")
compute_embeddings_and_save(adata_gtex, "gtex.h5ad")

adata_gtex_brain = filter_adata_by_tissue(adata_gtex, target_tissues="Brain", use_detail=False)
compute_embeddings_and_save(adata_gtex_brain, "gtex_brain.h5ad")

print("BrainSpan genes unique?", adata_bs.var_names.is_unique)
print("GTEx genes unique?", adata_gtex.var_names.is_unique)

# 2. 共通遺伝子の抽出
common_genes = np.intersect1d(adata_bs.var_names, adata_gtex.var_names)
print(f"Found {len(common_genes)} common genes.")

# 共通遺伝子のみに絞り込み
adata_bs = adata_bs[:, common_genes]
adata_gtex_brain = adata_gtex_brain[:, common_genes]

# 3. データの結合（修正箇所）
# label="batch": 結合後のデータに "batch" という列を作成し、データの由来を記録する
# keys=: その "batch" 列に入る具体的な値のリスト
adata = ad.concat(
    [adata_bs, adata_gtex_brain], 
    label="batch", 
    keys=["BrainSpan", "GTEx"],
    join="outer", # 念のためouterにしておくが、上で共通遺伝子に絞っているのでinnerでも同じ
    merge="unique" # 重複しないメタデータは保持する
)

# 4. 前処理（対数変換など）
sc.pp.log1p(adata) # log(x+1)変換
# 高変動遺伝子の抽出（Neural ODEの計算負荷を下げるため重要）
sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5, batch_key="batch")

print("Done integrating data!")

# PCAとUMAPの計算
sc.tl.pca(adata, svd_solver='arpack')
sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
sc.tl.umap(adata)

# 可視化：データセットごとの分布と、年齢（BrainSpanのみ）の分布を確認
sc.pl.umap(adata, color=["dataset", "age_numerical"], save="_integration_check.png")

# 5. 保存 (UMAP計算後に保存することでCellxgeneで可視化可能になります)
adata.write("brain_aging_integrated.h5ad")
print("Done! Saved to 'brain_aging_integrated.h5ad' with UMAP layout.")
