# MLflow Web UI 実験管理 & 可視化ダッシュボード活用ガイド

本ドキュメントでは、脳RNA加齢解析パイプライン（`neural_ode_ot`）における **MLflow Web UI の起動方法**、**画面構成の見方**、**各種幾何メトリクス・学習曲線の確認手順**、および **複数実験（Legacy RK4, OT-Flow Matching, Branched Mixture, Branched Schrödinger Bridge）の比較テクニック** を詳しく解説します。

---

## 1. 概要と目的

本パイプラインでは、従来の単一設定による実験から、OT-Flow Matching や二股分岐ODE/SDEといった多様な数理モデルの比較検討へと進化しています。
MLflow を利用することで以下のメリットが得られます：
- **ハイパーパラメータの自動記録**: `training_method`, `trajectory_mode`, `learnable_branch_age`, `branch_age`, `num_branches`, `sb_diffusion_scale` などの完全なトラッキング。
- **評価メトリクスの集中管理**: `pipeline/analysis/metrics.py` のダイナミクス幾何指標（`smoothness`, `emd`, `local_continuity` 等）の一元化。
- **高解像度 Figure のブラウザプレビュー**: 学習曲線、幾何品質ダッシュボード、二股軌道プロットをローカルファイルを探すことなくブラウザで即座に閲覧。
- **複数手法の横断比較 (Compare Runs)**: バーチャートや平行座標プロット、画像の並列比較により、手法ごとの改善効果を一目で把握。

---

## 2. 前提条件とセットアップ

### 2.1 環境へのインストール
現在の Pixi 仮想環境に `mlflow` がまだ入っていない場合は、以下のコマンドで環境に追加します：
```bash
pixi add mlflow
```
または pip 経由でインストール：
```bash
pixi run pip install mlflow
```

### 2.2 実験設定ファイル (YAML) での有効化
実験を実行する際、設定ファイル（例: `experiments/configs/exp_034_flow_matching_base.yaml`）で MLflow を有効化できます：
```yaml
mlflow:
    enabled: true
    experiment_name: "brain_aging_neural_ode"
    tracking_uri: null   # ローカル mlruns/ を使用する場合は null または "file:./mlruns"
    log_artifacts: true  # 生成された全 PNG/JSON を MLflow に自動同期
```
※ `enabled: false` または MLflow 未インストール時でも、パイプラインは安全にローカル保存のみを行い、エラーで停止することはありません（Graceful fallback 設計）。

---

## 3. Web UI サーバの起動と接続手順

### 3.1 ローカル環境の場合
リポジトリのルートディレクトリで以下のコマンドを実行します：
```bash
pixi run mlflow ui --port 5000
```
起動後、ブラウザで以下の URL にアクセスします：
> **http://localhost:5000**

ポートが既に使用されている場合は、`--port 5001` などを指定してください。

### 3.2 リモートサーバ（SSH ポートフォワード）の場合（推奨）
リモートマシン上で UI サーバを起動している場合、手元のクライアント PC から SSH ポートフォワードで接続するのが最も安全で確実です（Host 検証を意識せず利用可能）：
```bash
# クライアント端末のターミナルで実行
ssh -L 5000:localhost:5000 yamamoto@<remote-server-ip>
```
ポートフォワードを確立後、手元のブラウザで `http://localhost:5000` を開きます。

### 3.3 リモートサーバ（`--host 0.0.0.0` による直接アクセス）の場合
学内 LAN や VPN 等から直接 `http://<サーバIP>:5000` にアクセスしたい場合は、MLflow の Host 検証・CORS 設定を適切に指定する必要があります。

> [!WARNING]
> `--allowed-hosts` や `--cors-allowed-origins` は引数値（`"*"` 等）が必須です。引数を省略すると後続フラグ名が値として誤認識され、`Invalid Host header - possible DNS rebinding attack detected` エラーが発生します。

**【方法 A: ワイルドカード指定（推奨）】**
シェルのグロブ展開を防ぐため、必ずダブルクォートで `"*"` を囲んで指定します：
```bash
pixi run mlflow ui --port 5000 --host 0.0.0.0 --allowed-hosts "*" --cors-allowed-origins "*"
```

**【方法 B: セキュリティミドルウェアの無効化】**
ローカル・開発環境で手軽に接続したい場合は、検証ミドルウェアを一括無効化できます：
```bash
pixi run mlflow ui --port 5000 --host 0.0.0.0 --disable-security-middleware
```

---

## 4. Web UI の画面構成と見方

```
+-----------------------------------------------------------------------------------+
|  MLflow Experiments                    [ Search: params.trajectory_mode = '...' ] |
+-----------------------+-----------------------------------------------------------+
| [Experiments List]    | [Runs Table]                                              |
|                       |  [x] Run Name    | Method | Traj Mode | Smoothness | EMD  |
| > Default             |  [x] Exp-034_base| OT-FM  | single    | 1.1700     | 0.60 |
| > brain_aging_...     |  [x] Exp-035_mix | OT-FM  | branched  | 1.0500     | 0.58 |
|                       |  [x] Exp-032_rk4 | RK4-TM | single    | 7.0204     | 0.49 |
|                       |  -------------------------------------------------------  |
|                       |  [ Compare (3) ]  (クリックして複数比較画面へ)            |
+-----------------------+-----------------------------------------------------------+
```

### 4.1 Experiments リスト（左ペイン）
- プロジェクト単位（`brain_aging_neural_ode` 等）で実験が整理されています。
- 解析対象の実験名をクリックすると、その実験に属するすべての Run が右側のテーブルに表示されます。

### 4.2 Runs テーブル（中央ペイン）
- 実行された各試行（Run）が一行ずつ一覧表示されます。
- **Columns のカスタマイズ**:
  - テーブル右上の「Columns」ボタンをクリックし、表示したい指標（`metrics.smoothness`, `metrics.emd`, `metrics.local_continuity`, `params.trajectory_mode` 等）にチェックを入れることで、主要な結果を一目で一覧比較できます。
- **ソート機能**:
  - `metrics.smoothness` カラムのヘッダーをクリックすると、軌道の滑らかさ順（昇順＝高精度順）に並べ替えることができます。

---

## 5. 個別 Run 詳細画面の見方

任意の Run Name（または Start Time）をクリックすると、詳細画面が開きます。

### 5.1 Parameters タブ
パイプライン起動時に渡された全設定値が記録されています：
- `training_method`: `flow_matching` (シミュレーションフリー) または `trajectory_matching` (レガシーRK4)
- `trajectory_mode`: `single`, `branched_mixture`, `branched_sb`
- `branch_age`: 指定または初期の分岐年齢（例: `45.0`）
- `learnable_branch_age`: データ駆動学習が有効化されているか (`True`)
- `num_branches`: 分岐数（`2`）
- `sb_diffusion_scale`: Schrödinger Bridge SDE の拡散強度（`0.05`）

### 5.2 Metrics タブ
計算された幾何指標・忠実度指標が記録されています：
- **`smoothness` (小さいほど高精度)**:
  - 2階差分加速度ノルム $\sum \|rac{d^2x}{dt^2}\| dt$。非生物学的な急峻なジッターや振動の少なさを表します。
  - Legacy RK4（約 7.02）から OT-Flow Matching（約 1.17）へと劇的に改善したことが確認できます。
- **`local_continuity` (1.0 に近いほど高精度)**:
  - scTRAM 論文に準拠した局所連続性スコア。時間的に隣接する年齢スナップショットへの接続の一貫性を表します。
- **`emd` (小さいほど高精度)**:
  - 実細胞分布と再構成軌道間の Wasserstein-1 距離。ドナー集団の全体分布の再現性を表します。
- **`mse` / `r2_mean` / `r2_median`**:
  - 遺伝子発現空間における再構成誤差および決定係数。

### 5.3 Artifacts タブ（Figure & 出力ファイルのプレビュー）
パイプラインで生成されたすべての可視化画像が左ツリーに表示され、クリックするだけでブラウザ上で高解像度プレビューが可能です：
1. **`plots/training_loss_curves.png`**:
   - AE 再構成/共分散損失、Vector Field 総合損失（Log スケール）、ブランチ別損失、データ駆動分岐年齢（`branch_age`）の最適化収束推移の 4 パネル。
2. **`plots/trajectory_dynamics_quality.png`**:
   - ダイナミクス品質 4 指標バープロット、忠実度バープロット、時間加速度ノルムプロファイル、サマリーテキストの 4 パネル統合ダッシュボード。
3. **`plots/kinematics/kinematic_score_genes_*.png`**:
   - 上位高運動性遺伝子の発現軌道。二股分岐モード時は、Branch 0（実線：ベースライン）と Branch 1（破線：分岐病態/加速加齢）が色分け表示され、SDE 時は不確実性拡散帯（`fill_between`）が描画されます。
4. **`metrics.json` / `summary.txt`**:
   - 数値結果の生データ。

---

## 6. 複数手法の比較（Compare Runs）実践ガイド

異なる手法（Exp-032 vs Exp-034 vs Exp-035 vs Exp-036）を横断比較する際の手順です：

```mermaid
sequenceDiagram
    participant User as ユーザー
    participant UI as MLflow Runs Table
    participant Compare as Compare Runs 画面
    
    User->>UI: 比較したい複数の Run にチェックを入れる
    User->>UI: 「Compare」ボタンをクリック
    UI->>Compare: 比較ビューを表示
    Compare->>User: 1. Parameters 差分ハイライト
    Compare->>User: 2. Metrics バーチャート / 散布図比較
    Compare->>User: 3. Artifacts 並列画像比較 (Side-by-Side)
```

### ステップ 1: 比較対象の選択
1. Runs テーブルで、比較したい Run（例: `exp_032_legacy`, `exp_034_flow_matching_base`, `exp_035_branched_mixture`, `exp_036_branched_sb`）の左端チェックボックスにチェックを入れます。
2. テーブル上部に現れる青い **「Compare」** ボタンをクリックします。

### ステップ 2: パラメータ・メトリクスの差分比較
- **Overview テーブル**: 手法間で値が異なるパラメータ（`training_method`, `trajectory_mode` 等）がハイライトされます。
- **Metric Comparison (Charts)**:
  - 「Bar chart」を選択し、X軸に `Run Name`、Y軸に `smoothness` を選ぶと、手法ごとの滑らかさの改善度（7.02 $ightarrow$ 1.17 等）が棒グラフで直感的に可視化されます。
  - 「Scatter plot」で X軸に `emd`、Y軸に `smoothness` を配置すると、パレートフロント（分布再現性と滑らかさのトレードオフ）が一目で分かります。

### ステップ 3: アーティファクト画像の並列表示 (Artifact Compare)
- Compare 画面上部の **「Artifacts」** タブに切り替えます。
- ドロップダウンから `plots/trajectory_dynamics_quality.png` や `kinematic_score_genes_peak_trajectory_top30.png` を選択します。
- 選択した複数手法のプロットが**左右に並べて同期表示**され、二股分岐の有無や軌道の滑らかさの違いを直接目視で比較検証できます。

---

## 7. トラブルシューティング & Tips

| 状況 / 症状 | 原因 | 対処法 |
| :--- | :--- | :--- |
| `mlflow: command not found` | 仮想環境に未インストール | `pixi add mlflow` または `pixi run pip install mlflow` を実行してください。 |
| `Address already in use` | ポート 5000 が別プロセスで使用中 | `pixi run mlflow ui --port 5001` のように空いているポートを指定してください。 |
| Web UI に新しい実験結果が出ない | 実験設定で `mlflow.enabled: false` になっている | YAML 設定ファイルで `mlflow.enabled: true` を指定して再実行してください。 |
| `Invalid Host header - possible DNS rebinding attack detected` | `--host 0.0.0.0` 起動時に `--allowed-hosts` の引数値を省略したか、Host 検証に引っかかった | `pixi run mlflow ui --port 5000 --host 0.0.0.0 --allowed-hosts "*"` または `--disable-security-middleware` を付与して起動してください。 |
| リモートの UI にアクセスできない | ポートフォワードが未確立 | 手元の端末で `ssh -L 5000:localhost:5000 user@server` を実行してください。 |
| バックグラウンドで常時起動したい | ターミナルを閉じるとサーバが終了する | `nohup pixi run mlflow ui --port 5000 > mlflow.log 2>&1 &` でバックグラウンド起動してください。 |
