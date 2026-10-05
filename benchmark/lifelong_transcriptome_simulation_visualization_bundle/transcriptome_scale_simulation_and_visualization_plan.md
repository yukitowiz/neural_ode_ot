# Transcriptome-scale Lifelong Brain Simulation and Visualization

## 概要

本実験では、エラー指標の数値出力だけでなく、**約20,000の protein-coding genes を模した transcriptome-scale simulation data** を生成し、Neural ODE、spline、Gaussian process などの推定結果を、真の軌跡および uncertainty とともに直感的に可視化する。

シミュレーションは、次の二層に分ける。

1. **理論的 simulation**
   - 少数遺伝子
   - 単純な既知軌跡
   - Gap 幅を厳密に制御
   - 理論的な error scaling を検証

2. **Transcriptome-scale simulation**
   - 約20,000 genes
   - Low-rank shared trajectory basis
   - BrainSpan＋GTEx-like age distribution
   - Count noise、dataset effect、region effect
   - AnnData 形式
   - Representative gene visualization
   - Model uncertainty の可視化

20,000遺伝子 simulation だけで理論的 scaling を検証しようとせず、**理論との直接対応と、実データに近い現実性を分けて評価する**ことが重要である。

---

# 生成するシミュレーションデータ

デフォルトでは、各条件について次を生成する。

- 20,000 synthetic protein-coding genes
- 1,000 samples
- 401点の ground-truth age grid
- Negative-binomial counts
- `log1p(CPM)` 観測値
- BrainSpan-like / GTEx-like dataset effect
- Brain region effect
- Gene-specific dispersion
- Heteroscedastic noise
- Gene-specific dataset offset / scale
- 8種類の trajectory family

## Trajectory family

以下の遺伝子軌跡を混在させる。

- Stable
- Developmental up
- Developmental down
- Transient
- U-shaped
- Aging up
- Aging down
- Multi-phase

これにより、単純な単調変化だけでなく、胎児期・小児期・成熟期・老化期の異なる変化パターンを含むデータを構成する。

---

# AnnData の構成

シミュレーションデータは、学習用観測データと dense ground-truth grid の二つの `.h5ad` ファイルに分ける。

## `observations.h5ad`

Samples × genes の学習用データである。

```text
X
└── observed log1p(CPM)

layers
├── counts
└── truth_log1p

obs
├── age_years
├── age_scaled
├── dataset
├── donor_id
├── region
├── sex
└── library_size

var
├── gene_symbol
├── biotype = protein_coding
├── trajectory_family
├── dispersion
├── dataset_offset
└── dataset_scale

varm
└── basis_loadings
```

### 各要素の意味

- `X`：モデルに入力する observed `log1p(CPM)`
- `layers["counts"]`：negative-binomial model から生成した count matrix
- `layers["truth_log1p"]`：観測年齢における noise-free expression
- `obs`：sample-level metadata
- `var`：gene-level metadata
- `varm["basis_loadings"]`：low-rank trajectory basis に対する各遺伝子の loading

## `truth_grid.h5ad`

Dense age grid × genes の ground truth である。

```text
X
└── true trajectory on dense age grid

obs
├── age_scaled
└── age_years

layers
├── pred__neural_ode
├── std__neural_ode
├── pred__matern_gp
├── std__matern_gp
└── pred__spline
```

予測結果を `truth_grid.h5ad` の `layers` に追加することで、次を同じ遺伝子順序で比較できる。

- Ground truth
- Neural ODE prediction
- Spline prediction
- Gaussian process prediction
- Seed ensemble uncertainty
- Bootstrap uncertainty
- Predictive uncertainty

---

# 年齢分布のシナリオ

以下の年齢密度を比較する。

```text
brainspan_gtex_like
uniform
early_sparse
adult_sparse
central_gap
```

## `brainspan_gtex_like`

胎児期・出生後早期・小児期・若年成人期に BrainSpan-like samples を置き、成人期から老年期に GTEx-like samples を多く配置する。

## `uniform`

全 lifespan に一様に sample を配置する。Sampling irregularity がない理想条件として用いる。

## `early_sparse`

発達初期の sample を減らし、成人期を密にする。

## `adult_sparse`

発達期を密にし、成人期・老化期を疎にする。

## `central_gap`

中間年齢域に明示的な空白区間を作り、gap interpolation の限界を評価する。

---

# シミュレーションデータの生成

## 必要なパッケージ

```bash
pip install numpy pandas scipy matplotlib anndata h5py
```

比較モデルを同じ環境で実行する場合は、次も追加する。

```bash
pip install scikit-learn torch torchdiffeq
```

## 基本実行

```bash
python simulate_lifelong_anndata.py \
  --output-root simulated_anndata \
  --n-genes 20000 \
  --n-samples 1000 \
  --replicates 3 \
  --scenarios \
    brainspan_gtex_like \
    uniform \
    early_sparse \
    adult_sparse \
    central_gap
```

## 出力構造

```text
simulated_anndata/
├── brainspan_gtex_like/
│   ├── replicate_000/
│   │   ├── observations.h5ad
│   │   ├── truth_grid.h5ad
│   │   └── manifest.csv
│   ├── replicate_001/
│   └── replicate_002/
├── uniform/
├── early_sparse/
├── adult_sparse/
└── central_gap/
```

---

# 実際の BrainSpan＋GTEx 年齢分布の利用

最終的には、理想化した近似分布だけでなく、現在使用している BrainSpan＋GTEx metadata の年齢分布を直接利用する。

次の形式の CSV を用意する。

```csv
age_years,dataset,region,sex
-0.42,BrainSpan,cortex,M
-0.25,BrainSpan,cortex,F
8,BrainSpan,frontal_cortex,M
25,GTEx,cortex,F
63,GTEx,frontal_cortex,M
```

実行例：

```bash
python simulate_lifelong_anndata.py \
  --output-root simulated_real_design \
  --n-genes 20000 \
  --n-samples 1000 \
  --replicates 10 \
  --age-template-csv real_age_template.csv \
  --scenarios brainspan_gtex_like
```

この方法により、次を実データと一致させられる。

- Donor age distribution
- BrainSpan / GTEx sample ratio
- Region distribution
- Prenatal / postnatal imbalance
- Adult overlap
- 実際の最大 gap
- Local sampling density

最終的な主解析では、**実際の donor age、dataset、region 構成を再標本化した simulation**を優先する。

---

# モデル予測の格納

モデルの推定結果は、`truth_grid.h5ad` の `layers` に追加する。

```python
import anndata as ad

truth = ad.read_h5ad("truth_grid.h5ad")

truth.layers["pred__neural_ode"] = neural_ode_mean.astype("float32")
truth.layers["std__neural_ode"] = neural_ode_std.astype("float32")

truth.layers["pred__matern_gp"] = gp_mean.astype("float32")
truth.layers["std__matern_gp"] = gp_std.astype("float32")

truth.layers["pred__spline"] = spline_mean.astype("float32")

truth.write_h5ad(
    "truth_grid_with_predictions.h5ad",
    compression="gzip",
)
```

予測配列の shape は次とする。

```text
n_grid × n_genes
```

遺伝子順序は `truth.var_names` と完全に一致させる。

## 推奨する layer naming convention

```text
pred__<model>
std__<model>
lower__<model>
upper__<model>
```

例：

```text
pred__neural_ode
std__neural_ode
pred__matern_gp
std__matern_gp
pred__spline
```

Seed ensemble と donor bootstrap を区別する場合は、次のように分ける。

```text
std_seed__neural_ode
std_bootstrap__neural_ode
lower_seed__neural_ode
upper_seed__neural_ode
lower_bootstrap__neural_ode
upper_bootstrap__neural_ode
```

---

# Figure 生成

## 実行方法

```bash
python visualize_lifelong_benchmark.py \
  --observations observations.h5ad \
  --truth-grid truth_grid_with_predictions.h5ad \
  --metrics gene_metrics.csv \
  --output figures
```

`gene_metrics.csv` は少なくとも次の形式とする。

```csv
model,gene_id,ISE,GapISE,DISE
neural_ode,ENSGSIM00000000001,0.12,0.31,0.47
matern_gp,ENSGSIM00000000001,0.15,0.26,0.35
spline,ENSGSIM00000000001,0.18,0.42,0.29
```

---

# 自動生成する Figures

## Figure 1：年齢分布

```text
figure_01_age_design.png
```

以下を並べて表示する。

- Chronological age
- モデルに投入する transformed age
- BrainSpan-like / GTEx-like sample density

これにより、実際の年齢軸での sample density と、モデル内部の time scale での密度を区別できる。

## Figure 2：Expression landscape

```text
figure_02_expression_landscape.png
```

変動の大きい100遺伝子を選び、sample を年齢順に並べた heatmap を表示する。

視覚的に確認する項目：

- 発達初期の急激な変化
- 成人期の plateau
- Aging transition
- Dataset 境界
- Sampling の疎な区間
- Region effect

## Figure 3：遺伝子軌跡 gallery

```text
figure_03_gene_trajectory_gallery.png
```

以下の規則から代表遺伝子を自動選択する。

- `high_true_variance`
- `stable_control`
- `high_global_error`
- `high_gap_error`
- `high_uncertainty`

各 panel に次を重ねる。

- Observed samples
- Ground truth
- Neural ODE prediction
- Spline prediction
- GP prediction
- 95% uncertainty band

単に都合のよい代表例を選ぶのではなく、**事前に定義した選択規則で表示対象を決める**。

## Figure 4：モデル別エラー

```text
figure_04_model_error_summary.png
```

モデルごとに次の分布を boxplot で表示する。

- ISE
- GapISE
- DISE

外れ値に支配されないよう、主表示は log scale とする。

## Figure 5：Sampling density・error・uncertainty

```text
figure_05_error_uncertainty_vs_density.png
```

横軸：

```text
Distance to nearest observed age
```

縦軸：

- Mean absolute error
- Mean predictive standard deviation

これにより、データから離れるほど次が生じるかを確認する。

1. 実際のエラーが増える。
2. モデルの uncertainty も増える。
3. Neural ODE が gap 内で過信していない。

---

# 代表遺伝子の選択規則

Figure に載せる遺伝子は、恣意的に選ばず、あらかじめ定義した規則で選択する。

## High true variance

Ground-truth trajectory の lifespan 全体での分散が大きい遺伝子。

```python
true_variance = truth.X.var(axis=0)
```

発達・加齢変化が大きく、モデル間の差が視覚的に分かりやすい。

## Stable control

Ground-truth trajectory の分散が小さい遺伝子。

モデルが不要な turning point や人工的変動を生成していないかを確認する negative control として用いる。

## High global error

ISE が大きい遺伝子。

```text
ISE = ∫ (prediction - truth)^2 dt
```

モデルが全 lifespan にわたって苦手とする trajectory pattern を確認する。

## High gap error

GapISE が大きい遺伝子。

```text
GapISE = ∫gap (prediction - truth)^2 dt
```

観測のない区間で特に失敗する遺伝子を確認する。

## High uncertainty

Seed ensemble、bootstrap、GP predictive variance などが大きい遺伝子。

不確実性が実際のエラーと対応するかを確認する。

## High disagreement

Neural ODE、spline、GP の予測差が大きい遺伝子。

これは ground truth のない実データでも利用できる selection criterion である。

---

# 追加すべき論文用 Figures

今回の基本コードに加え、最終的には次を用意する。

## Gap width vs GapISE

- Log–log plot
- Model 別回帰線
- 理論的 scaling の参照線

回帰式：

$$
\log(\operatorname{GapISE})
=
\alpha+\gamma\log\Delta+\varepsilon
$$

## Calibration plot

- Nominal coverage
- Empirical coverage
- Gap 内と gap 外を分離

## Seed ensemble と bootstrap の比較

- Optimization uncertainty
- Sampling uncertainty
- 両者を別々の ribbon で表示

## Trajectory disagreement heatmap

- Genes × age
- Seed 間標準偏差
- Bootstrap 間標準偏差
- Architecture 間 disagreement

## Feature recovery

- Peak age
- Turning point
- Adult slope
- Prenatal-to-postnatal transition
- Maximum derivative

## Age-stage 別 performance

- Prenatal
- Infancy
- Childhood
- Adolescence
- Adult
- Aging

## Dataset residual

- BrainSpan-like residual
- GTEx-like residual
- Adult-overlap region
- Dataset classifier accuracy

---

# 実験規模の推奨

20,000遺伝子すべてについて、すべてのモデルを個別に学習すると、特に gene-wise Gaussian process の計算量が大きくなる。

## Neural ODE

20,000遺伝子を現在の latent/shared model のまま評価する。

## Spline

20,000遺伝子すべてで実行してよい。

## Matérn GP

以下の層別 subset で実行する。

- 高変動遺伝子：500
- 低変動 control：200
- Neural ODE high-error：500
- Neural ODE high-uncertainty：500
- 各 trajectory family：100ずつ
- Random protein-coding genes：500

重複を除いた2,000から3,000遺伝子程度で十分である。

GP を20,000遺伝子すべてに適用することは科学的に必須ではない。GP の役割は、**全遺伝子で勝敗を決めることではなく、gap 内 uncertainty の統計的な監査基準を提供すること**である。

---

# メモリと計算量

1,000 samples × 20,000 genes の `float32` matrix は、圧縮前で約80 MBである。

主なデータは次のように保存する。

- Counts：CSR sparse matrix
- Observed expression：`float32`
- Truth grid：`float32`
- HDF5 gzip compression
- Scenario / replicate ごとにファイルを分割

Sample 数や age grid を大きくする場合は、次を検討する。

- Grid point を減らす。
- Scenario ごとに別ファイルにする。
- Prediction layer をモデル別ファイルに分ける。
- AnnData backed mode を利用する。
- Gene subset で図を生成する。

---

# 推奨する解析の流れ

## Step 1：データ生成

各 sampling scenario と replicate について、`observations.h5ad` と `truth_grid.h5ad` を生成する。

## Step 2：モデル学習

同じ `observations.h5ad` を用いて次を学習する。

- Neural ODE
- ODE block を除いた MLP
- Cubic smoothing spline
- Matérn GP subset

## Step 3：Dense-grid prediction

各モデルの予測を `truth_grid.h5ad` の layers に格納する。

## Step 4：数値評価

遺伝子ごとに次を計算する。

- ISE
- GapISE
- DISE
- Peak-age error
- Turning-point error
- Adult-slope error
- Coverage
- Interval width
- Error–uncertainty correlation

## Step 5：代表遺伝子選択

事前定義した selection rule に従って、Figure に表示する遺伝子を決定する。

## Step 6：Figure 生成

次を生成する。

- Age-density plot
- Expression heatmap
- Representative trajectory gallery
- Error boxplot
- Error / uncertainty vs sampling distance
- Gap-scaling plot
- Coverage calibration
- Seed / bootstrap stability

## Step 7：実データへの対応

シミュレーションで有効だった選択規則と可視化を、そのまま BrainSpan＋GTEx 実データに適用する。

実データでは ground truth がないため、次を代替指標とする。

- Pseudo-gap prediction error
- Model disagreement
- Seed variation
- Donor-bootstrap variation
- Adult-overlap concordance
- Dataset-transfer prediction
- Normalization sensitivity

---

# 最終的な実験構成

最終的な検証は次の二層とする。

## Layer 1：理論的 simulation

- 少数遺伝子
- 単純な既知 trajectory
- Gap 幅を厳密に制御
- 理論的 error scaling を評価
- Neural ODE、spline、GP を比較

## Layer 2：Transcriptome-scale simulation

- 約20,000 protein-coding genes
- Low-rank shared basis
- BrainSpan＋GTEx-like age distribution
- Count noise
- Dataset effect
- Region effect
- AnnData 形式
- Prediction / uncertainty layers
- Representative gene visualization

この構成により、理論的な問いと、実際の lifelong brain transcriptome 解析に近い問いを混同せずに評価できる。
