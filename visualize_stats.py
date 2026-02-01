import sys
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 設定: スタイル
sns.set_theme(style="whitegrid")

# def visualize_stats(file_path="brain_aging_integrated.h5ad"):
file_path="brain_aging_integrated.h5ad"
print(f"Loading {file_path}...")
try:
    adata = sc.read_h5ad(file_path)
except FileNotFoundError:
    print("Error: File not found. Please check the path.")
    sys.exit(0)
    # return

# --- 1. データ準備 ---
# obs（メタデータ）を取得
df = adata.obs.copy()

# 必須カラムの確認と修正（実際のデータに合わせて適宜変更してください）
# 想定カラム名: 'age_numerical' (数値年齢), 'dataset' (BrainSpan/GTEx), 'sex', 'region'

# もし age_numerical がなければ、age カラムから変換を試みる（例）
if 'age_numerical' not in df.columns and 'age' in df.columns:
    print("Converting 'age' string to numerical...")
    def convert_age(x):
        if isinstance(x, str):
            if 'pcw' in x: return (float(x.replace(' pcw', '')) - 40) / 52  # 胎児期はマイナス年齢
            if 'mos' in x: return float(x.replace(' mos', '')) / 12
            if 'yrs' in x: return float(x.replace(' yrs', ''))
            if '-' in x: return float(x.split('-')) # GTExの範囲表記 (20-29など)
        return float(x)
    df['age_numerical'] = df['age'].apply(convert_age)

# データセットのソースがない場合は仮定する（年齢で分離）
if 'dataset' not in df.columns:
    df['dataset'] = np.where(df['age_numerical'] < 20, 'BrainSpan', 'GTEx')

# --- 2. プロット作成 ---
fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(2, 2)

# [左上] 年齢分布のヒストグラム (Dataset別)
ax1 = fig.add_subplot(gs[0,0])
sns.histplot(
    data=df, x="age_numerical", hue="dataset", 
    bins=50, kde=False, palette="viridis", element="step", ax=ax1
)
ax1.set_title("Distribution of Samples by Age", fontsize=16)
ax1.set_xlabel("Age (Years) [Negative = Prenatal]", fontsize=12)
ax1.set_ylabel("Number of Samples", fontsize=12)
# 0歳（誕生）にラインを引く
ax1.axvline(0, color='red', linestyle='--', label='Birth')
# ax1.legend()

# [右上] 性別分布 (Dataset別)
ax2 = fig.add_subplot(gs[0,1])
if 'sex' in df.columns:
    sns.countplot(data=df, x="dataset", hue="sex", palette="pastel", ax=ax2)
    ax2.set_title("Sex Distribution by Dataset", fontsize=16)
else:
    ax2.text(0.5, 0.5, "Sex info not found", ha='center')

# [下] 脳領域ごとのサンプル数 (Dataset別)
ax3 = fig.add_subplot(gs[1, :])
if 'region' in df.columns or 'structure_acronym' in df.columns:
    region_col = 'region' if 'region' in df.columns else 'structure_acronym'
    # サンプル数が多い順にソート
    order = df[region_col].value_counts().index
    sns.countplot(
        data=df, x=region_col, hue="dataset", 
        order=order, palette="magma", ax=ax3
    )
    ax3.set_title("Sample Count by Brain Region", fontsize=16)
    ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha='right')
    ax3.set_xlabel("Region / Structure", fontsize=12)
else:
    ax3.text(0.5, 0.5, "Region info not found", ha='center')

plt.tight_layout()
plt.savefig("dataset_statistics_summary.png", dpi=300)
print("Saved summary plot to 'dataset_statistics_summary.png'")

# --- 3. 数値要約の出力 ---
print("\n--- Summary Statistics ---")
print(f"Total Samples: {len(df)}")
print(f"Age Range: {df['age_numerical'].min():.2f} to {df['age_numerical'].max():.2f} years")
print("\nSample counts by Dataset:")
print(df['dataset'].value_counts())

if 'sex' in df.columns:
    print("\nSex ratio:")
    print(df['sex'].value_counts())

# if __name__ == "__main__":
#     visualize_stats()
