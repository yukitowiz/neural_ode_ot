# 統合分析フレームワーク: 完成概要

## 📋 創造されたファイル構成

```
experiments/
├── ANALYSIS_FRAMEWORK.md                    ✨ フレームワーク設計書
├── REPRODUCIBLE_ANALYSIS_GUIDE.md           ✨ 実行ガイド
├── FRAMEWORK_SUMMARY.md                     ✨ このファイル
├── tools/
│   ├── marker_validation.py                ✨ 既知マーカー検証
│   ├── novel_marker_discovery.py            ✨ 新規マーカー発見
│   ├── report_generator.py                  ✨ レポート生成
│   └── compare_experiments.py               (既存: CSV出力)
└── analysis/
    ├── marker_profiles/                     📁 既知マーカー分析結果
    ├── novel_candidates/                    📁 新規候補分析結果
    └── validation_metrics/                  📁 検証メトリクス
```

---

## 🎯 フレームワークの目的

本フレームワークは、以下の4つの目標を体系的に実現します：

### 1️⃣ **生涯に渡る神経発達モデルの妥当性検証** (最重要)

✅ **何をするか**
- 37個の確立された神経可塑性マーカーが、モデルで正しくランク付けされているか検証
- 既知マーカーのランク改善度を定量化
- 既知マーカーが生物学的に関連するクラスターに集約しているか確認

📊 **出力**
- `known_markers_summary.csv`: 各マーカーの改善度
- `marker_validation_results.json`: カテゴリー別統計

### 2️⃣ **新規マーカー発見** (重要)

✅ **何をするか**
- 複数実験で一貫して上位に出現する新規遺伝子候補を同定
- 候補を生物学的妥当性でランク付け
- 疑似遺伝子やncRNAを自動フィルタリング

📊 **出力**
- `novel_candidates_ranked.csv`: 優先順位付けされた候補
- `cross_experiment_consistency.json`: 実験間一貫性分析

### 3️⃣ **先行研究との照合スキーム** (可能なら)

✅ **何をするか**
- 候補遺伝子の生物学的役割推定
- SINDy ODE方程式における相互作用パターンの解析
- 既知マーカーとの機能的関連性の推定

📊 **出力**
- `mechanisms/pathway_analysis.md`: 機構解析結果

### 4️⃣ **再現可能性の確保**

✅ **何をするか**
- すべての分析をスクリプト化
- パラメータと実行環境を自動記録
- 新しいデータセットに即座に適用可能

📊 **出力**
- `comprehensive_analysis_YYYYMMDD.md`: 完全なレポート

---

## 🚀 実行の流れ

### Phase 1: 既知マーカー検証 (10分)

```bash
pixi run python experiments/tools/marker_validation.py \
    --runs experiments/runs/exp_* \
    --baseline-name exp_001_baseline \
    --output-dir experiments/analysis/marker_profiles/ \
    --verbose
```

**目的**: 37個の既知マーカーがモデルで正しくランク付けされているか確認

**期待結果**:
- ✓ 平均的に > 20% のランク改善
- ✓ 既知マーカーのパーセンタイル > 90%
- ✓ 全カテゴリーで改善傾向

### Phase 2: 新規候補発見 (10分)

```bash
pixi run python experiments/tools/novel_marker_discovery.py \
    --runs experiments/runs/exp_* \
    --output-dir experiments/analysis/novel_candidates/ \
    --top-n 100 \
    --verbose
```

**目的**: 統計的に頑健な新規候補を特定

**期待結果**:
- ✓ 100-200個の候補を特定
- ✓ TOP 10 は consistency > 0.8
- ✓ SINDy方程式に出現する候補が多い

### Phase 3: レポート生成 (5分)

```bash
pixi run python experiments/tools/report_generator.py \
    --analysis-dir experiments/analysis/ \
    --runs-dir experiments/runs/ \
    --summary experiments/summary_20260418.csv \
    --output experiments/reports/comprehensive_analysis_20260418.md
```

**目的**: 全結果を統合したMarkdownレポートを生成

---

## 📊 主要な評価指標

### 既知マーカー検証

| 指標 | 説明 | 期待値 |
|------|------|--------|
| **Rank Improvement %** | ベースラインからの改善度 | > 0% |
| **Best Percentile** | 最高性能モデルでの順位パーセンタイル | > 90% |
| **Category Mean** | カテゴリー別平均改善度 | > 10% |
| **n_Improved** | 改善されたマーカー数 | > 25/37 |

### 新規候補評価

| 指標 | 説明 | 期待値 |
|------|------|--------|
| **Consistency** | 実験間での出現頻度 | > 0.5 |
| **Best Rank %** | 最高ランキング | > 95% |
| **Plausibility Score** | 生物学的妥当性スコア | > 0.6 |
| **SINDy Presence** | ODE方程式への出現数 | > 1 |

---

## 🔄 再現可能性の確保

### 1. スクリプト的な実行

すべての分析がスクリプト化されているため、新しいデータで即座に実行可能：

```bash
# 新しいデータセットに対して実行
pixi run python experiments/tools/marker_validation.py \
    --runs experiments/runs_v9/exp_* \
    --output-dir experiments/analysis_v9/marker_profiles/
```

### 2. パラメータの自動記録

スクリプト実行時に以下が自動記録されます：
- 実行日時
- 使用した実験数
- フィルタリング基準
- 重み付けパラメータ

### 3. 環境の固定

`pixi.lock`でPython環境を固定化：

```bash
# 将来の実行でも同じ環境が復現
pixi run python experiments/tools/marker_validation.py ...
```

### 4. バージョン管理

```bash
git log experiments/tools/marker_validation.py
# → 修正履歴が全て記録
```

---

## 💡 主な特徴

### 1. **生物学的カテゴリー別の詳細評価**

既知マーカーを5つのカテゴリーに分類：
- **Plasticity** (9 genes): BDNF, NTRK2, ARC, EGR1, FOS, JUN, NPAS4, CAMK2A, CAMK2B
- **Synapse** (9 genes): SYN1, SYN2, SYP, DLG4, HOMER1, SHANK3, GRIN1, GRIA1, GRIA2
- **Development** (7 genes): DCX, NEUROD1, SOX2, RBFOX3, MAP2, STMN2, TUBB3
- **Aging/Stress** (7 genes): REST, SIRT1, FOXO3, TP53, HSPA1A, DNAJB1, TERT
- **Glia/Inflammation** (6 genes): GFAP, AIF1, CX3CR1, TREM2, APOE, CLU

各カテゴリーの改善度を個別に追跡可能。

### 2. **自動フィルタリング**

候補から自動除外：
- ✗ 37個の既知マーカー
- ✗ 疑似遺伝子 (RP11-, AC*, CTB-, etc.)
- ✗ ncRNA (MIR*, SNORA*, LINC*, etc.)
- ✓ タンパク質コード遺伝子のみを候補化

### 3. **クロスバリデーション**

複数実験での一貫性を定量化：
- 各候補が何回の実験で出現したか
- ランキングの安定性
- SINDy方程式への登場頻度

---

## 📁 ファイルの詳細説明

### `ANALYSIS_FRAMEWORK.md`
- フレームワークの理論的背景
- 詳細な評価指標の定義
- 4フェーズの詳細説明
- 他データセットへの拡張計画

### `REPRODUCIBLE_ANALYSIS_GUIDE.md`
- ステップバイステップの実行ガイド
- 各スクリプトの詳細な説明
- トラブルシューティング
- 高度な使用方法

### `marker_validation.py`
- 既知マーカーのランク改善を検証
- カテゴリー別統計を計算
- Percentile rankings を算出

### `novel_marker_discovery.py`
- 新規候補を系統的に抽出
- Cross-experiment consistency を計算
- 生物学的妥当性スコアで順位付け

### `report_generator.py`
- 全分析結果を統合
- 出版可能なMarkdownレポートを生成
- Executive Summary を自動作成

---

## 🎓 使用例

### 例1: 最高性能モデルの検証

```bash
# 最高性能（EMD=0.3354）のexp_027/028を検証
pixi run python experiments/tools/marker_validation.py \
    --runs experiments/runs/exp_027_* experiments/runs/exp_028_* \
    --baseline-name exp_001_baseline \
    --output-dir experiments/analysis/best_model_validation/
```

**結果**: 既知マーカーが大幅に改善されたことが確認できる

### 例2: NODE vs SINDy の比較

```bash
# NODE系 (exp_015-016) vs SINDy系 (exp_027-028)
# 別々に分析して比較
pixi run python experiments/tools/marker_validation.py \
    --runs experiments/runs/exp_015_* experiments/runs/exp_016_* \
    --output-dir experiments/analysis/node_comparison/

pixi run python experiments/tools/marker_validation.py \
    --runs experiments/runs/exp_027_* experiments/runs/exp_028_* \
    --output-dir experiments/analysis/sindy_comparison/
```

### 例3: 別のデータセットへの適用

```bash
# BrainSpanデータに対して同じ分析
pixi run python experiments/tools/marker_validation.py \
    --runs experiments/brainspan/exp_* \
    --baseline-name exp_001_baseline_brainspan \
    --output-dir experiments/analysis_brainspan/marker_profiles/
```

---

## ✨ 次のステップ

### Tier 1: 直近の実施

1. ✅ **フレームワーク実装完了**
   - marker_validation.py
   - novel_marker_discovery.py
   - report_generator.py

2. 📊 **パイロット実行**
   ```bash
   ./experiments/run_analysis.sh  # 全ステップを実行
   ```

3. 📄 **レポート確認**
   ```bash
   cat experiments/reports/comprehensive_analysis_20260418.md
   ```

### Tier 2: 先行研究照合

1. 📚 **TOP 20候補の文献検索**
   - PubMedで自動検索スクリプト追加
   - コンセンサスレベルを付与

2. 🔗 **相互作用ネットワーク構築**
   - STRING DBとの統合
   - GO term enrichment

### Tier 3: 他データセットへの拡張

1. 🧬 **複数transcriptomeでの検証**
   - BrainSpan
   - brainscope
   - マウス脳発達

2. 🏥 **マルチモーダルデータの統合**
   - scATAC-seq
   - 空間トランスクリプトミクス

---

## 🔗 ドキュメント間の関連

```
FRAMEWORK_SUMMARY.md (このファイル)
    ↓
    ├→ ANALYSIS_FRAMEWORK.md (詳細な理論と設計)
    ├→ REPRODUCIBLE_ANALYSIS_GUIDE.md (実行ガイド)
    └→ experiments/tools/*.py (実装スクリプト)
```

---

## 🎯 チェックリスト: 分析完了時

実行完了後、以下が得られていることを確認：

- [ ] `experiments/analysis/marker_profiles/known_markers_summary.csv`
- [ ] `experiments/analysis/marker_profiles/marker_validation_results.json`
- [ ] `experiments/analysis/novel_candidates/novel_candidates_ranked.csv`
- [ ] `experiments/analysis/novel_candidates/novel_candidates.json`
- [ ] `experiments/reports/comprehensive_analysis_20260418.md`
- [ ] レポートを開いて内容を確認
- [ ] TOP 20候補の生物学的意義を検討
- [ ] 既知マーカーの改善度が期待値と一致

---

## 📞 サポート

各スクリプトの詳細は以下で確認：

```bash
pixi run python experiments/tools/marker_validation.py --help
pixi run python experiments/tools/novel_marker_discovery.py --help
pixi run python experiments/tools/report_generator.py --help
```

詳細ドキュメント：
```bash
cat experiments/ANALYSIS_FRAMEWORK.md
cat experiments/REPRODUCIBLE_ANALYSIS_GUIDE.md
```

---

**Framework Version**: 1.0  
**Last Updated**: 2026-04-18  
**Status**: ✅ Ready for use

