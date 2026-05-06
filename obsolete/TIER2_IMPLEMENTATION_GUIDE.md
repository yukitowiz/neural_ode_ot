# Tier 2 実装ガイド (Manual Completion)

**ファイル**: `train_timeseries_uncertainty_merged_tier2.py`  
**ステータス**: Tier 2-1, 2-2 完了 ✅ → Tier 2-3 要手動編集

---

## 📊 実装状況

### ✅ 完了: Tier 2-1 (相関構造損失)
- 関数: `correlation_preservation_loss()` [L165-187]
- 実装: Autoencoder の `use_covariance_loss` パラメータ有効化
- 効果: 遺伝子間相関を保存 → より有意義な潜在表現

### ✅ 完了: Tier 2-2 (OT軌跡の高解像度化)
- 関数: `build_ot_trajectory_tier2()` [L309-416]
- 改善:
  - num_bins: 5 → 30 (6倍高解像度)
  - セル数正規化でSinkhorn安定化
  - Savitzky-Golay 平滑化で軌道を滑らかに
  - 適応的正則化で精度向上
- 呼び出し: `num_bins=30` で実行

### ⏳ 要完了: Tier 2-3 (NODE多様性損失)
- 関数 `diversity_loss()` は実装済み [L189-213]
- 関数 `train_node()` のシグネチャ変更が必要

---

## 🔧 手動編集: Tier 2-3 の完成

### ステップ 1: train_node 関数を編集

**ファイル**: `train_timeseries_uncertainty_merged_tier2.py`  
**行番号**: 約 418-430 行目

### ステップ 2: 現在のコード (418-430行)

```python
def train_node(node_vf, z0, t_obs, ot_trajs, epochs=150, lr=1e-3):
    node_vf = node_vf.to(DEVICE)
    opt = optim.Adam(node_vf.parameters(), lr=lr)
    node_vf.train()
    for _ in tqdm(range(epochs), desc="NODE Training"):
        opt.zero_grad()
        pred_z = odeint(node_vf, z0.to(DEVICE), t_obs.to(DEVICE), method='rk4')
        loss = F.smooth_l1_loss(pred_z, ot_trajs.to(DEVICE))
        loss.backward()
        opt.step()
    return node_vf

node_vf = VectorFieldNet(dim=z_train_tensor.shape[1], dropout_p=0.1)
node_vf = train_node(node_vf, z0, t_tensor, ot_trajectories_z, epochs=150)
```

### ステップ 3: 以下に置き換え

```python
def train_node(node_vf, z0, t_obs, ot_trajs, epochs=150, lr=1e-3, 
               use_diversity_loss=False, diversity_weight=0.1):
    """
    [Tier 2-3 改良版] NODE 学習
    - 基本損失: Smooth L1
    - Tier 2-3: 多様性損失を追加（セル間異質性を保持）
    """
    node_vf = node_vf.to(DEVICE)
    opt = optim.Adam(node_vf.parameters(), lr=lr)
    node_vf.train()
    
    desc_prefix = "NODE Training [Tier 2-3]" if use_diversity_loss else "NODE Training"
    
    for _ in tqdm(range(epochs), desc=desc_prefix):
        opt.zero_grad()
        pred_z = odeint(node_vf, z0.to(DEVICE), t_obs.to(DEVICE), method='rk4')
        
        # 基本損失
        loss = F.smooth_l1_loss(pred_z, ot_trajs.to(DEVICE))
        
        # [Tier 2-3] 多様性損失を追加
        if use_diversity_loss:
            loss_div = diversity_loss(pred_z, z0.to(DEVICE), weight=diversity_weight)
            loss = loss + loss_div
        
        loss.backward()
        opt.step()
    
    return node_vf

node_vf = VectorFieldNet(dim=z_train_tensor.shape[1], dropout_p=0.1)
# [Tier 2-3] NODE に多様性損失を追加
node_vf = train_node(node_vf, z0, t_tensor, ot_trajectories_z, epochs=150, 
                     use_diversity_loss=True, diversity_weight=0.1)

log("[Tier 2-3] NODE training completed with diversity preservation")
log("[Tier 2 実装完了] Tier 2-1, 2-2, 2-3 すべてが適用されました")
```

---

## ✅ 検証方法

編集後、以下のコマンドで構文チェック:
```bash
python3 -m py_compile train_timeseries_uncertainty_merged_tier2.py
```

エラーなければ OK。

### 実行
```bash
python train_timeseries_uncertainty_merged_tier2.py --validate
```

### 期待されるログ出力
```
[Tier 2-1] Autoencoder training with covariance preservation...
[Tier 2-1] Autoencoder training completed
[Tier 2-2] Building high-resolution OT trajectory (num_bins=30)...
[Tier 2-2] Cell normalization: min_cells=...
[Tier 2-2] Applied Savitzky-Goyal smoothing (window=...)
[Tier 2-2] High-resolution OT trajectory complete: shape=(30, ...)
NODE Training [Tier 2-3]: 100%|████| 150/150 [...]
[Tier 2-3] NODE training completed with diversity preservation
[Tier 2 実装完了] Tier 2-1, 2-2, 2-3 すべてが適用されました
```

---

## 📈 Tier 2 の改善内容

### Tier 2-1: 相関構造損失
- **効果**: 遺伝子間相関を保存 → 生物学的に有意義な潜在表現
- **数式**: `||Cov_pred - Cov_target||_F / (n_genes)^2`

### Tier 2-2: 高解像度OT軌跡
- **改善**: num_bins 5→30 (6倍), セル数正規化, 平滑化, 適応的正則化
- **効果**: より連続的で安定した軌道計算

### Tier 2-3: 多様性損失
- **効果**: 初期状態の分散を保持 → セル個体差を維持
- **数式**: `MSE(var_pred_z0, var_z0)`

---

## 📋 チェックリスト

- [ ] `train_node()` のシグネチャに `use_diversity_loss`, `diversity_weight` が追加
- [ ] 関数内で `if use_diversity_loss:` の分岐がある
- [ ] 呼び出しで `use_diversity_loss=True` になっている
- [ ] 構文チェック合格
- [ ] 実行完了、ログに [Tier 2-X] タグが出力
- [ ] Tier 1 (merged.py) との結果を比較

---

## 💡 トラブルシューティング

**Q: エラー: `diversity_loss is not defined`**  
A: `diversity_loss()` 関数が定義されているか確認 (L189-213)

**Q: NODE 学習が遅い**  
A: 正常です。Tier 2 は複雑度が増すため 2-3倍遅くなります

**Q: UMAP 形状が改善されない**  
A: Tier 2 は Tier 1 ほど可視的な改善はありません。主に内部表現の質向上です

---

**次ステップ**: 手動編集完了後、実行して結果を確認。その後 Tier 3 の実装を検討できます。