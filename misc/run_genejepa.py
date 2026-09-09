import torch
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import umap

# --- 仮想ライブラリ: GeneJEPAのAPIを想定 ---
# 実際には公式リポジトリのドキュメントに従ってimportしてください
try:
    from genejepa import GeneJEPA, Tokenizer
except ImportError:
    print("GeneJEPA not installed. Mocking classes for demonstration...")
    class GeneJEPA(torch.nn.Module):
        def __init__(self, output_dim=512):
            super().__init__()
            self.output_dim = output_dim
        def forward(self, x): return torch.randn(x.shape, self.output_dim)
        def get_embedding(self, x): return self.forward(x)
    class Tokenizer:
        def __call__(self, adata): return torch.tensor(adata.X)

# ==========================================
# 1. データ準備 & GeneJEPA用前処理
# ==========================================
def prepare_for_genejepa(adata_path):
    print(f"Loading {adata_path}...")
    adata = sc.read_h5ad(adata_path)
    
    # GeneJEPAは「生カウント」または「log1p」を想定していることが多い
    # Z-score化されたデータ(.X)ではなく、保存しておいた生データ(layers['counts'])を使うのが理想
    # なければ逆変換するか、現状のまま進める（Fourier encodingは連続値に強い）
    
    # ここでは.X をそのまま使用（log1p済みと仮定）
    print("Data shape:", adata.shape)
    
    # 年齢ラベルの取得
    if "age_numerical" in adata.obs:
        y_age = adata.obs["age_numerical"].values
    else:
        raise ValueError("age_numerical column not found in obs.")
        
    return adata, y_age

# ==========================================
# 2. GeneJEPAによる埋め込み抽出 (Inference)
# ==========================================
def extract_embeddings(adata, device):
    print("Initializing GeneJEPA model...")
    # 事前学習済みモデルのロード (例: Tahoe-100M)
    # model = GeneJEPA.from_pretrained("biostateai/tahoe-100m").to(device)
    model = GeneJEPA().to(device) # デモ用
    model.eval()
    
    # トークナイザー（遺伝子名をモデルの語彙IDに変換）
    # tokenizer = Tokenizer.from_pretrained("biostateai/tahoe-100m")
    # inputs = tokenizer(adata)
    
    # バッチ処理で埋め込みを作成
    print("Extracting embeddings (Latent Representation)...")
    batch_size = 128
    embeddings = []
    
    # 簡易的なバッチループ
    X_data = torch.tensor(adata.X if isinstance(adata.X, np.ndarray) else adata.X.toarray()).float()
    
    with torch.no_grad():
        for i in range(0, len(X_data), batch_size):
            batch = X_data[i : i+batch_size].to(device)
            # GeneJEPAのforward (または get_embedding)
            # 実際には遺伝子IDの指定なども必要
            emb = model.get_embedding(batch) 
            embeddings.append(emb.cpu().numpy())
            
    embeddings = np.vstack(embeddings)
    print("Embedding shape:", embeddings.shape)
    return embeddings

# ==========================================
# 3. 下流タスク: 老化予測と可視化
# ==========================================
def evaluate_aging_trajectory(embeddings, y_age, adata):
    print("\n--- Evaluating GeneJEPA Representations ---")
    
    # A. 年齢予測 (Regression)
    # 埋め込み空間上で「年齢」が線形に並んでいれば、高精度に予測できるはず
    X_train, X_test, y_train, y_test = train_test_split(embeddings, y_age, test_size=0.2, random_state=42)
    
    regressor = Ridge(alpha=1.0)
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)
    
    score = r2_score(y_test, y_pred)
    print(f"Age Prediction R2 Score: {score:.4f}")
    
    # B. 軌跡の可視化 (UMAP)
    print("Generating UMAP of GeneJEPA embeddings...")
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.3, metric='cosine')
    umap_emb = reducer.fit_transform(embeddings)
    
    # プロット
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(umap_emb[:, 0], umap_emb[:, 1], c=y_age, cmap='magma', alpha=0.6, s=10)
    plt.colorbar(scatter, label='Age (Years)')
    plt.title(f"GeneJEPA Latent Space (Age R2={score:.2f})")
    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    
    # データセットの由来も重ねて表示（バッチ効果が消えているか確認）
    # dataset_codes = adata.obs['dataset'].astype('category').cat.codes
    # plt.scatter(umap_emb[:, 0], umap_emb[:, 1], c=dataset_codes, cmap='tab10', alpha=0.1)
    
    plt.savefig("genejepa_aging_trajectory.png")
    print("Saved: genejepa_aging_trajectory.png")

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load
    adata, y_age = prepare_for_genejepa("brain_aging_integrated.h5ad")
    
    # 2. Embed
    # GeneJEPAを通して、2万次元の遺伝子発現を「意味のある」低次元ベクトル(512次元等)に変換
    embeddings = extract_embeddings(adata, device)
    
    # 3. Evaluate
    # そのベクトルを使って解析を行う
    evaluate_aging_trajectory(embeddings, y_age, adata)
