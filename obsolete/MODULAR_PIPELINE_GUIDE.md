# Neural ODE-OT Modular Pipeline Guide

このドキュメントは、リファクタリング後のモジュール化されたパイプラインの構造と使用方法について説明します。

## 1. 構造の概要

パイプラインは以下のディレクトリ構造に整理されています。

```
/
├── unified_pipeline_runner.py  # 統合実行スクリプト（メインエントリーポイント）
├── train_timeseries_uncertainty_v*.py # v1-v13 の薄いラッパー
├── modules/
│   ├── config.py               # デフォルト設定とスタイル定義
│   ├── io.py                   # 設定のロード、データの読み書き
│   ├── models.py               # ニューラルネットワークモデル (AE, Transformer, NODE/SDE)
│   ├── pipeline_logic.py       # 訓練ループ、OT計算、SINDy解析などの主要ロジック
│   ├── clustering.py           # キネマティック特徴抽出、クラスタリング、アブレーション解析
│   ├── plotting.py             # 全ての可視化ロジック
│   └── utils.py                # ログ、スナップショット、安定性評価などのユーティリティ
└── target_gene_sets.py         # 解析対象となる遺伝子セットの定義
```

## 2. 実行方法

### 標準的な実行
`v1` から `v13` までの各バージョンは、個別のラッパースクリプトから実行できます。これらは自動的に歴史的なハイパーパラメータを適用します。

```bash
python train_timeseries_uncertainty_v12.py --out_dir ./results_v12
```

### 統合ランナーの使用
`unified_pipeline_runner.py` を直接使用して、特定のバージョンを指定して実行することも可能です。

```bash
python unified_pipeline_runner.py --version v13 --out_dir ./results_v13
```

### カスタム設定の使用
YAML形式の設定ファイルを指定して、パラメータを上書きできます。

```bash
python train_timeseries_uncertainty_v12.py --config my_config.yaml
```

## 3. 主要な機能と出力

### 解析機能
- **OT-coupled NODE/SDE**: 最適輸送に基づいた潜在空間での軌道学習。
- **Kinematic Clustering**: 発現量、速度、加速度に基づく遺伝子クラスタリング。
- **Ablation Analysis**: 力学的特徴の組み合わせによるクラスタリング精度の変化を検証。
- **Module-specific SINDy**: 各遺伝子クラスタの支配方程式を個別に抽出。
- **Uncertainty Estimation**: MC Dropoutを用いた軌道の不確実性可視化。

### 出力ファイル
解析結果は指定された出力ディレクトリ内の `plots/` およびテキストファイルとして保存されます。

- **metrics.json**: EMD, Smoothness, scTRAM, SINDy R2などの定量評価指標。
- **summary.txt / evaluation_summary.txt**: 解析結果のサマリー。
- **sindy_equations.txt**: 抽出された全クラスタの方程式。
- **plots/**:
    - `clusters/`: クラスタ別の詳細解析パネル。
    - `kinematics/`: UMAP、アブレーション解析、グローバルランキング、相関ヒートマップ。
    - `markers/`: 主要マーカーごとの詳細軌道（Raw, Dot, Similar-to, Violin）。

## 4. 開発と拡張

新しい解析機能を追加する場合は、以下の手順を推奨します：

1. **計算ロジック**: `modules/pipeline_logic.py` または `modules/utils.py` に追加。
2. **可視化**: `modules/plotting.py` に追加。
3. **統合**: `unified_pipeline_runner.py` の `run_standard_pipeline` 関数内で呼び出しを構成。

---
*Created on: 2026-05-05*
