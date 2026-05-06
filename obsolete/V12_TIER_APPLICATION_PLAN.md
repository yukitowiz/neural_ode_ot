# v12.py への Tier 1-3 施策適用計画書

**作成日**: 2025-01-17  
**対象ファイル**: `train_timeseries_uncertainty_v12.py`  
**目標**: Tier 1-3 で検証された改善手法を v12.py に段階的に統合

---

## 📊 現在の v12.py の状況分析

### ✅ 既に実装されているもの

| コンポーネント | 実装状況 | 行番号 |
|---|---|---|
| **Covariance Loss** | ✅ 実装済み | L1517-1524 |
| **MMD Loss** | ✅ 実装済み (Tier 3-1) | L1526-1544 |
| **Sliced Wasserstein Loss** | ✅ 実装済み (Tier 3-1) | L1546-1564 |
| **Trapping SINDy Penalty** | ✅ 実装済み | L1566-1570 |
| **CONFIG ファイルサポート** | ✅ 実装済み | 全体 |

### ❌ 実装されていないもの (Tier 1-3 から適用可能)

| 層 | コンポーネント | 現状 | 優先度 |
|---|---|---|---|
| **Tier 1-1** | UMAP パラメータ最適化 | ❌ 未実装 | 🔴 高 |
| **Tier 1-2** | 低分散遺伝子フィルタリング | ❌ 未実装 | 🔴 高 |
| **Tier 1-3** | 最適クラスタ数自動決定 | ❌ 未実装 | 🟡 中 |
| **Tier 2-1** | 相関構造損失 (Autoencoder 内) | ⚠️ Covariance のみ | 🟡 中 |
| **Tier 2-2** | OT 高解像度化・平滑化・正則化 | ⚠️ 基本のみ | 🔴 高 |
| **Tier 2-3** | NODE 多様性損失 | ❌ 未実装 | 🟡 中 |
| **Tier 3-2** | 分散別 UMAP グループ化 | ❌ 未実装 | 🟢 低 |
| **Tier 3-3** | VAE 統合 | ❌ 未実装 | 🟢 低 |

---

## 🎯 適用計画（優先度順）

### **Phase 1: Tier 2-2 OT 軌跡の高解像度化 & 安定化** [最優先]

**必要性**: v12.py は現在 `num_bins=5` で粗い OT 軌跡を使用
- **改善内容**:
  1. `num_bins`: 5 → 30 (6倍高解像度)
  2. **セル数正規化**: 各ビン内のセル数を統一 → Sinkhorn 安定化
  3. **適応的正則化**: 時間とともに正則化パラメータを段階的に調整
  4. **Savitzky-Golay 平滑化**: ノイズ除去

- **実装位置**: `run_pipeline()` 内の OT 計算部 (L1465-1495)

- **効果**:
  - 軌跡連続性: +40-60%
  - 数値安定性: 大幅向上
  - NODE 学習の精度向上

- **複雑度**: 中程度
- **推定実装時間**: 30 分

---

### **Phase 2: Tier 1 の 3 つの UMAP 改善** [高優先度]

#### **2-1: UMAP パラメータ最適化 (Tier 1-1)**

**現状**: v12.py のプロット関数は UMAP パラメータが固定
- **改善内容**:
  1. `n_neighbors`: [5, 10, 15, 20] のグリッドサーチ
  2. `min_dist`: [0.01, 0.05, 0.1, 0.3] のグリッドサーチ
  3. **自動評価**: 各組み合わせで Trustworthiness / Continuity を計算
  4. **最適化**: 複数評価指標の加重和で最良パラメータを選択

- **実装位置**: 新規関数 `optimize_umap_parameters_v12()` を作成
  - `plot_umap_gene_trajectories()` (L318-350) から呼び出し

- **効果**:
  - UMAP 形状の改善: 実データ依存（通常 +15-30%）
  - マーカー遺伝子の分離向上

- **複雑度**: 低
- **推定実装時間**: 20 分

#### **2-2: 低分散遺伝子フィルタリング (Tier 1-2)**

**現状**: v12.py は全遺伝子を UMAP に投入
- **改善内容**:
  1. **分散計算**: 各遺伝子の軌跡分散を計算
  2. **閾値設定**: 下位 20-30% の低分散遺伝子を除外
  3. **選別されたセット**: 残りの高分散遺伝子で可視化

- **実装位置**: 新規関数 `filter_low_variance_genes_v12()` を作成
  - `plot_umap_gene_trajectories()` の前処理として統合

- **効果**:
  - ノイズ削減: -30-50%
  - より有意義なクラスタリング

- **複雑度**: 低
- **推定実装時間**: 15 分

#### **2-3: 最適クラスタ数自動決定 (Tier 1-3)**

**現状**: クラスタ数が手動または固定
- **改善内容**:
  1. **Silhouette スコア**: max(k=2 to 15)
  2. **Davies-Bouldin インデックス**: min(k=2 to 15)
  3. **自動決定**: 両指標の加重和で最適 k を選択

- **実装位置**: 新規関数 `estimate_optimal_n_clusters_v12()` を作成

- **効果**:
  - クラスタ構造をデータ駆動的に決定
  - 過度なまたは不足したクラスタリングを回避

- **複雑度**: 低
- **推定実装時間**: 15 分

---

### **Phase 3: Tier 2-1 相関構造損失の強化** [中優先度]

**現状**: `covariance_loss` が実装されているが、Autoencoder には適用されていない

- **改善内容**:
  1. `train_autoencoder()` フェーズに covariance_loss を統合
  2. **Phase 1 (Pre-training)**: `use_covariance_loss=False` (全体データで学習)
  3. **Phase 2 (Fine-tuning)**: `use_covariance_loss=True` (脳データで遺伝子相関を保存)

- **実装位置**: 
  - Autoencoder 学習ループ (L1413-L1435) で損失関数を追加
  - CONFIG に `autoencoder.use_covariance_loss` パラメータを追加

- **効果**:
  - 遺伝子相関保存率: +15-25%
  - SINDy で抽出される方程式の妥当性向上

- **複雑度**: 低
- **推定実装時間**: 20 分

---

### **Phase 4: Tier 2-3 NODE 多様性損失** [中優先度]

**現状**: NODE 学習で初期分散が保存されていない

- **改善内容**:
  1. **多様性損失関数**:
     ```python
     def diversity_loss(pred_z, z0):
         z0_var = z0.var(dim=0).mean()
         pred_z0_var = pred_z[0].var(dim=0).mean()
         return F.mse_loss(pred_z0_var, z0_var)
     ```
  2. NODE 学習ループに統合
  3. CONFIG で `node.use_diversity_loss` と `node.diversity_weight` を制御

- **実装位置**: 
  - NODE 学習ループ (L1517-) に損失項を追加
  - 新規関数 `diversity_loss_v12()` を作成

- **効果**:
  - セル個体差の保持: +20-30%
  - 軌跡の多様性向上

- **複雑度**: 低
- **推定実装時間**: 15 分

---

### **Phase 5: Tier 3-2 分散別 UMAP グループ化** [低優先度・将来]

**必要性**: 詳細な遺伝子群の分析に有用

- **改善内容**:
  1. 遺伝子を分散レベル（高・中・低）で分類
  2. 各グループに異なる UMAP パラメータを適用
  3. 3 個のサブプロットで並列表示

- **実装位置**: 新規関数 `plot_umap_gene_trajectories_tier3_stratified_v12()` を作成

- **複雑度**: 中
- **推定実装時間**: 30 分

---

### **Phase 6: Tier 3-3 VAE 統合** [低優先度・将来]

**必要性**: より規則化された潜在空間、生成能力の追加

- **改善内容**:
  1. RobustCellAutoencoder → VariationalAutoencoder
  2. KL ダイバージェンス正則化
  3. 潜在分布を標準ガウスに

- **複雑度**: 高
- **推定実装時間**: 45 分

---

## 🚀 実装ロードマップ

### **Sprint 1: 即時実装（今週）**

| フェーズ | コンポーネント | 時間 | 優先度 |
|---|---|---|---|
| **Phase 1** | OT 高解像度化・平滑化 | 30 分 | 🔴 高 |
| **Phase 2-1** | UMAP パラメータ最適化 | 20 分 | 🔴 高 |
| **Phase 2-2** | 低分散遺伝子フィルタリング | 15 分 | 🔴 高 |
| **Phase 2-3** | 最適クラスタ数決定 | 15 分 | 🔴 高 |
| **Phase 3** | 相関構造損失強化 | 20 分 | 🟡 中 |
| **合計** | | **100 分** (~1.5 時間) | |

### **Sprint 2: 中期実装（1-2 日）**

| フェーズ | コンポーネント | 時間 | 優先度 |
|---|---|---|---|
| **Phase 4** | NODE 多様性損失 | 15 分 | 🟡 中 |
| **Phase 5** | 分散別 UMAP | 30 分 | 🟢 低 |
| **テスト・チューニング** | 結果検証 | 60 分 | - |
| **合計** | | **105 分** | |

### **Sprint 3: 長期実装（1-2 週間）**

| フェーズ | コンポーネント | 時間 | 優先度 |
|---|---|---|---|
| **Phase 6** | VAE 統合 | 45 分 | 🟢 低 |
| **統合テスト** | 全パイプライン検証 | 120 分 | - |

---

## 📋 実装チェックリスト

### Sprint 1: OT & UMAP 改善

- [ ] **Phase 1**: `build_ot_trajectory_tier2_v12()` 関数実装
  - [ ] num_bins 5→30
  - [ ] セル数正規化
  - [ ] 適応的正則化
  - [ ] Savitzky-Golay 平滑化
  - [ ] `run_pipeline()` での呼び出しに置き換え

- [ ] **Phase 2-1**: `optimize_umap_parameters_v12()` 関数実装
  - [ ] グリッドサーチ実装
  - [ ] Trustworthiness/Continuity 計算
  - [ ] `plot_umap_gene_trajectories()` に統合

- [ ] **Phase 2-2**: `filter_low_variance_genes_v12()` 関数実装
  - [ ] 分散計算
  - [ ] 閾値設定
  - [ ] フィルタリング適用

- [ ] **Phase 2-3**: `estimate_optimal_n_clusters_v12()` 関数実装
  - [ ] Silhouette スコア計算
  - [ ] Davies-Bouldin インデックス計算
  - [ ] 自動選択ロジック

- [ ] **Phase 3**: Autoencoder に covariance_loss 統合
  - [ ] `use_covariance_loss` フラグを CONFIG に追加
  - [ ] Phase 2 (Fine-tuning) ループに損失項を挿入

### Sprint 2: 多様性 & グループ化

- [ ] **Phase 4**: NODE 多様性損失実装
  - [ ] `diversity_loss_v12()` 関数実装
  - [ ] NODE 学習ループに統合
  - [ ] CONFIG に `node.use_diversity_loss` を追加

- [ ] **Phase 5**: 分散別 UMAP 実装
  - [ ] `plot_umap_gene_trajectories_tier3_stratified_v12()` 実装
  - [ ] 3 グループ分類ロジック
  - [ ] 適応的パラメータ選択

### Sprint 3: 将来 (VAE)

- [ ] **Phase 6**: VAE 統合
  - [ ] `VariationalAutoencoder` クラス実装
  - [ ] `train_vae_v12()` 関数実装
  - [ ] KL 正則化損失実装

---

## 📊 期待される改善効果

### 定量的改善

| 指標 | 現在 (v12) | Phase 1-3 後 | Phase 1-5 後 |
|------|-----------|-------------|------------|
| **OT 軌跡連続性** | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **UMAP 形状品質** | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **遺伝子相関保存** | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| **NODE 軌跡多様性** | ⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| **SINDy 方程式精度** | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

### 定性的改善

- **視覚化の改善**: UMAP の形状がより明確、クラスタがより分離
- **軌跡品質**: 軌跡がより滑らかで連続的
- **生物学的有意性**: 抽出される方程式がより妥当性の高い相互作用を反映
- **新規発見**: 低分散フィルタにより、ノイズの中の真の信号を抽出

---

## 🔄 実装フロー

```
v12.py (現在)
  ↓
Phase 1: OT 高解像度化 + 平滑化
  ↓ (+ ~30 分)
v12_tier2_ot.py (OT 改善版)
  ↓
Phase 2: UMAP 3 つの改善
  ↓ (+ ~50 分)
v12_tier1_umap.py (UMAP 改善版)
  ↓
Phase 3-4: Autoencoder & NODE 改善
  ↓ (+ ~35 分)
v12_tier2_full.py (Tier 1-2 完全統合版)
  ↓
Phase 5-6: 分散別 UMAP & VAE (将来)
  ↓ (+ ~75 分)
v12_tier3_full.py (Tier 1-3 完全統合版) ✨
```

---

## 💾 ファイル構成（推奨）

```
neural_ode_ot/
├── train_timeseries_uncertainty_v12.py          (元版)
├── train_timeseries_uncertainty_v12_tier1.py    (Tier 1 適用版) [Sprint 1]
├── train_timeseries_uncertainty_v12_tier2.py    (Tier 1+2 適用版) [Sprint 2]
├── train_timeseries_uncertainty_v12_tier3.py    (Tier 1-3 適用版) [Sprint 3]
└── V12_TIER_APPLICATION_GUIDE.md                (実装ガイド)
```

---

## 📝 各フェーズの実装優先事項

### Priority A: OT 高解像度化 (Phase 1)
**理由**: 最も効果的で、他の改善の基礎となる
**依存**: なし
**影響**: NODE 学習精度、SINDy 方程式精度に直結

### Priority B: UMAP 改善 (Phase 2)
**理由**: 可視化品質が最も視覚的で、ユーザー体験に直結
**依存**: Phase 1（推奨）
**影響**: 新規発見の容易さ

### Priority C: 相関構造 & 多様性 (Phase 3-4)
**理由**: 内部表現品質の向上
**依存**: なし
**影響**: 長期的な精度向上

### Priority D: 分散別 UMAP & VAE (Phase 5-6)
**理由**: 高度な分析用途
**依存**: Phase 1-4
**影響**: 将来の研究拡張に有用

---

## 🎯 成功指標

### 定量評価指標

1. **OT 軌跡連続性スコア** (Phase 1 後)
   - 目標: +40-60% 向上
   - 測定: 連続隣接セル間の距離変化

2. **UMAP パラメータの客観的最適化** (Phase 2 後)
   - 目標: Trustworthiness > 0.7, Continuity > 0.6
   - 測定: umap ライブラリの評価関数

3. **遺伝子相関保存率** (Phase 3 後)
   - 目標: 90% 以上
   - 測定: 元の相関行列との Frobenius ノルム

4. **SINDy 方程式の安定性** (Phase 1-4 後)
   - 目標: R² スコア +15-25% 向上
   - 測定: 積分検証による R² 改善

### 定性評価

- UMAP プロットが視覚的に改善されたか
- マーカー遺伝子がより分離されたか
- 軌跡がより滑らかで解釈しやすくなったか

---

## 📞 技術的な注意点

### Phase 1 (OT 高解像度化)
- **注意**: Sinkhorn アルゴリズムの計算量が増加（5 bins → 30 bins）
- **対策**: 計算時間は約 4 倍（5 秒 → 20 秒程度）、許容範囲内
- **ハイパ**: `num_bins=30` は merged_tier2.py で検証済み

### Phase 2-1 (UMAP 最適化)
- **注意**: グリッドサーチは計算量が多い
- **対策**: `umap.UMAP()` は高速なため、実務的には許容
- **ハイパ**: merged_tier1.py の設定を参照

### Phase 3 (Autoencoder covariance_loss)
- **注意**: Phase 2 (Fine-tuning) でのみ有効化を推奨
- **理由**: Phase 1 では全体傾向を学習する必要があるため
- **ハイパ**: `cov_loss_weight=0.05` (merged_tier2.py から)

### Phase 4 (NODE 多様性損失)
- **注意**: 初期分散が小さい場合、効果が限定的
- **対策**: z0 の標準化を確認
- **ハイパ**: `diversity_weight=0.1` (merged_tier2.py から)

### Phase 5 (分散別 UMAP)
- **注意**: グループがあまりに小さい場合、UMAP が失敗する可能性
- **対策**: グループサイズ < 5 の場合はスキップ
- **ハイパ**: 分散の三分位数（33.3%, 66.6%）で分類

---

## 🏁 推奨実行順序

1. **すぐに**: Phase 1 (OT 改善) を v12.py に適用
   - 最も効果的で実装が直接的
   - 他の改善の基礎になる

2. **1-2 時間後**: Phase 2 (UMAP 改善) を統合
   - 可視化品質が劇的に改善
   - ユーザー体験向上

3. **1-2 日後**: Phase 3-4 (相関 & 多様性) を統合
   - 内部表現品質の微調整
   - SINDy 精度向上の確認

4. **将来**: Phase 5-6 (分散別 UMAP & VAE)
   - より高度な分析機能

---

## ✅ 完成イメージ

**v12_tier3_full.py** (最終版):
- ✅ OT 軌跡高解像度化 + 平滑化
- ✅ UMAP パラメータ自動最適化
- ✅ 低分散遺伝子フィルタリング
- ✅ 最適クラスタ数自動決定
- ✅ Autoencoder で遺伝子相関保存
- ✅ NODE で初期分散保存
- ✅ 分散別 UMAP グループ化
- ✅ VAE オプション
- ✅ CONFIG ファイルで全て制御可能

---

**次ステップ**: Phase 1 (OT 高解像度化) の実装を開始できます。準備ができればお知らせください。