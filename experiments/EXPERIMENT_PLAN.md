# 実験計画書 (EXPERIMENT_PLAN.md)
neural_ode_ot プロジェクト — 実験管理と再現ワークフロー
作成日: 2026-04-14
最終更新: 2026-04-15

## 重要: ここから実データ前提で再出発する
- これまでの考察と結論は、すべてデモデータ由来の結果を含んでいる。
- そのため、既存の「結論」は採用せず、GTEx 実データで最初からやり直す。
- 今後の実験・figure・考察は、`./data/gtex.h5ad` と `./data/gtex_brain.h5ad` が揃っていることを前提にする。
- データが無い場合はそこで止め、モック生成や demo 分岐には戻らない。
- 実験ログは `experiments/runs/` に残し、各 run を実データのみで比較する。

## Figure 情報の整理
### 保存先
- すべての図は各 run ディレクトリ内の `plots/` に保存する。
- 例: `experiments/runs/exp_YYYYMMDD_HHMMSS/plots/`

### 主要 figure とファイル名
| 分類 | ファイル名 | 内容 | 主に見るべき点 |
|---|---|---|---|
| UMAP | `kinematic_umap_clusters.png` | 速度・加速度を含む遺伝子動態の UMAP | cluster 分離、marker の位置 |
| 代表軌道 | `cluster_{c}_top_trajectories.png` | 各クラスタの代表遺伝子軌道 | 時系列の形、代表性 |
| 不確実性 | `uncertainty_bands_top_genes.png` | top genes の平均軌道と不確実性帯 | ばらつき、潰れ具合 |
| 類似遺伝子 | `similar_genes_correlation_heatmap.png` | 代表遺伝子同士の相関ヒートマップ | 類似軌道、モジュール性 |
| marker 要約 | `marker_cluster_summary.png` | marker と cluster の対応表 | 既知 marker の整合性 |
| SDE 診断 | `sde_uncertainty_diagnostics.png` | SDE の drift / diffusion に由来する揺らぎ | diffusion の強さ、分布幅 |

### figure の読み方
- UMAP は「遺伝子の動態がどのクラスタに分かれたか」を見る入口。
- 代表軌道は「そのクラスタの動きが biologically らしいか」を確認する図。
- 不確実性帯は「NODE / SDE がどれくらい多様性を保持しているか」を見る図。
- 類似遺伝子ヒートマップは「代表遺伝子の周辺に似た動きをする遺伝子が集まっているか」を確認する図。
- marker 要約は「既知 marker が想定クラスタに落ちているか」を一目で確認する図。
- SDE 診断は「drift と diffusion の寄与の違い」を見るための図。

### 出力確認の最低チェック
- `plots/` が生成されているか
- `kinematic_umap_clusters.png` が出ているか
- `marker_cluster_summary.png` で既知 marker の対応が見えるか
- `uncertainty_bands_top_genes.png` で帯が極端に潰れていないか
- SDE 実験では `sde_uncertainty_diagnostics.png` が出ているか

## 追加メモ: Trapping SINDy の優先度引き上げ
- 優先度中の `unbalanced OT` の前に、SINDy 側の安定性をさらに強める `Trapping SINDy` を先に検討する。
- この記述を含む従来の結論群も、デモデータ由来として再評価し直す。
- 次の段階では、実データで forward stability と trapping penalty の両方を比較する。
- 実装フックがどうであれ、採用判断は実データの再実行結果だけで行う。

## 追加メモ: Trapping SINDy の優先度引き上げ
- 優先度中の `unbalanced OT` の前に、SINDy 側の安定性をさらに強める `Trapping SINDy` を先に検討する。
- 現時点では `FiniteDifference + degree=1 + threshold=0.05` が forward stable だが、より強い理論的安定性を目指すため、Lyapunov 型の拘束や発散抑制ペナルティを追加する。
- 次の段階では、`Trapping SINDy` を短期〜中期の境目に置き、`forward stability` より厳しい採用条件として扱う。
- 現状、Trapping SINDy の実装フックは追加済みで、次は trapping penalty の重みと degree 1 / 2 の比較を回す段階である。

目的:
- SINDy の過学習抑制、Neural ODE / OT の manifold 保存性 (scTRAM) 改善を系統的に評価する。
- 各実験を「差分で比較」できるようにし、再現性・追跡可能性を担保する運用ルールを定める。
- 実験の仮説、観察、次の打ち手をこのノートに継続記録し、後から比較可能にする。
- これらの候補順位はすべてデモ結果に依存していたため、いったん白紙に戻す。
- 次の比較対象は、実データで再実行した結果から改めて決める。

## まとめ用の実験表
| 系統 | 主候補 | 比較候補 | 主な評価軸 | 現時点の結論 |
|---|---|---|---|---|
| SINDy | `exp_014_degree1_finite_thresh_0_05_forward` | `SmoothedFiniteDifference + threshold=0.05 + degree=2` | `forward stability`, `R^2`, `nonzero terms` | 主候補は degree=1 の安定モデル |
| NODE | `exp_015_node_covloss_0_1` | `exp_016_node_covloss_0_5`, `exp_019_node_mmd_0_1`, `exp_020_node_mmd_0_5`, `exp_021_node_swd_0_1`, `exp_022_node_swd_0_5`, `exp_029_node_sde_0_1`, `exp_030_node_sde_0_5` | `EMD`, `scTRAM`, `node_covariance_norm_mean`, `sctram_local_continuity`, `sctram_sequential_emd`, `sde_diffusion_mean`, `sde_diffusion_std` | covariance loss 0.1 が第一候補 |
| OT | `exp_017_ot_eps_0_05` | `exp_018_ot_eps_0_5` | `EMD`, `scTRAM`, 過平滑化の有無 | `eps=0.05` がバランス良好 |
| 指標改善 | `sctram_local_continuity`, `sctram_sequential_emd` | 既存の `scTRAM` | manifold continuity の妥当性 | 現在は改善版指標を採用候補に追加 |
| 未検討項目 | `unbalanced OT`, `Sliced-Wasserstein` | `Trapping SINDy`, `DFM`, `SDE / generative model` | 研究拡張性 | 優先度をつけて段階的に検討 |


## まとめ用の実験表
| 系統 | 主候補 | 比較候補 | 主な評価軸 | 現時点の結論 |
|---|---|---|---|---|
| SINDy | `exp_014_degree1_finite_thresh_0_05_forward` | `SmoothedFiniteDifference + threshold=0.05 + degree=2` | `forward stability`, `R^2`, `nonzero terms` | 主候補は degree=1 の安定モデル |
| NODE | `exp_015_node_covloss_0_1` | `exp_016_node_covloss_0_5`, `exp_019_node_mmd_0_1`, `exp_020_node_mmd_0_5`, `exp_021_node_swd_0_1`, `exp_022_node_swd_0_5`, `exp_029_node_sde_0_1`, `exp_030_node_sde_0_5` | `EMD`, `scTRAM`, `node_covariance_norm_mean`, `sctram_local_continuity`, `sctram_sequential_emd`, `sde_diffusion_mean`, `sde_diffusion_std` | covariance loss 0.1 が第一候補 |
| OT | `exp_017_ot_eps_0_05` | `exp_018_ot_eps_0_5` | `EMD`, `scTRAM`, 過平滑化の有無 | `eps=0.05` がバランス良好 |
| 指標改善 | `sctram_local_continuity`, `sctram_sequential_emd` | 既存の `scTRAM` | manifold continuity の妥当性 | 現在は改善版指標を採用候補に追加 |
| 未検討項目 | `unbalanced OT`, `MMD / Sliced-Wasserstein` | `Trapping SINDy`, `DFM`, `SDE / generative model` | 研究拡張性 | 優先度をつけて段階的に検討 |


## まとめ用の実験表
| 系統 | 主候補 | 比較候補 | 主な評価軸 | 現時点の結論 |
|---|---|---|---|---|
| SINDy | `exp_014_degree1_finite_thresh_0_05_forward` | `SmoothedFiniteDifference + threshold=0.05 + degree=2` | `forward stability`, `R^2`, `nonzero terms` | 主候補は degree=1 の安定モデル |
| NODE | `exp_015_node_covloss_0_1` | `exp_016_node_covloss_0_5`, `exp_019_node_mmd_0_1`, `exp_020_node_mmd_0_5`, `exp_021_node_swd_0_1`, `exp_022_node_swd_0_5`, `exp_029_node_sde_0_1`, `exp_030_node_sde_0_5` | `EMD`, `scTRAM`, `node_covariance_norm_mean`, `sctram_local_continuity`, `sctram_sequential_emd`, `sde_diffusion_mean`, `sde_diffusion_std` | covariance loss 0.1 が第一候補 |
| OT | `exp_017_ot_eps_0_05` | `exp_018_ot_eps_0_5` | `EMD`, `scTRAM`, 過平滑化の有無 | `eps=0.05` がバランス良好 |
| 指標改善 | `sctram_local_continuity`, `sctram_sequential_emd` | 既存の `scTRAM` | manifold continuity の妥当性 | 現在は改善版指標を採用候補に追加 |
| 未検討項目 | `unbalanced OT`, `MMD / Sliced-Wasserstein` | `Trapping SINDy`, `DFM`, `SDE / generative model` | 研究拡張性 | 優先度をつけて段階的に検討 |


## 追加メモ: 今回の考察（2026-04-14）
- `exp_20260414_231139` を baseline、`exp_20260414_231921` を `SmoothedFiniteDifference` 版として比較した。
- `EMD`, `smoothness`, `scTRAM` はほぼ同じで、平均軌道や大域的な連続性には差が小さい。
- 一方で SINDy の式は `SmoothedFiniteDifference` 版の方が係数の絶対値が大きく、非ゼロ項数も増えた。
- 例として `sindy_max_coeff_abs` は 1.66323 → 2.17776、`sindy_total_nonzero_terms` は 184 → 188 に増加した。
- この差は、微分推定法を変えたことで STLSQ の threshold=0.01 が相対的に弱くなり、過学習寄りの多項式近似が起きた可能性を示唆する。
- したがって次の優先課題は、微分法の比較だけでなく、threshold / alpha / degree の再調整と、forward simulation による安定性確認である。
- まずは短期計画として `SmoothedFiniteDifference` 版で threshold スイープ、続いて degree=1 の比較を行う。
- 必要に応じて、微分法そのものの診断（FiniteDifference と SmoothedFiniteDifference の dX/dt 分布比較）も行う。

## 追加メモ: threshold sweep の結果（2026-04-15）
- `SmoothedFiniteDifference` を固定したうえで threshold をスイープした。
- `threshold=0.02` はまだ過学習寄りで、`sindy_total_nonzero_terms=315` と非常に多い。
- `threshold=0.05` では `sindy_total_nonzero_terms=194`、`sindy_max_coeff_abs=0.764...` と大きく改善し、現時点で最もバランスが良い候補になった。
- `threshold=0.1` では `sindy_total_nonzero_terms=73` まで減るが、`R^2` が大きく落ちる。
- `threshold=0.2` ではほぼ落としすぎで、一部クラスタの `R^2` が負になった。
- したがって、次の基準候補は `SmoothedFiniteDifference + threshold=0.05` とする。
- `degree=1` は解釈性は高いが、説明力が下がるため補助候補として扱う。
- 今後はこの設定を起点に、`FiniteDifference` との比較、`alpha` の調整、forward stability の確認を進める。

## 追加メモ: alpha sweep の結果（2026-04-15）
- `threshold=0.05` を固定して `alpha` をスイープした。
- `alpha=0.01` では `sindy_total_nonzero_terms=203` とやや多めだが、`R^2` は高い。
- `alpha=0.05` では `sindy_total_nonzero_terms=194`、`sindy_max_coeff_abs=0.764...` で、引き続きバランスが良い。
- `alpha=0.1` では `sindy_total_nonzero_terms=188`、`sindy_max_coeff_abs=0.650...` とやや簡潔になり、係数もさらに抑えられた。
- 現時点では `alpha=0.05` を主候補、`alpha=0.1` を保守的候補として扱う。
- `degree=1` は補助候補として引き続き有効だが、最終採用は forward stability まで確認して決める。
- 次の最優先課題は、SINDy 式を先の時刻まで積分して発散しないかを判定する forward stability の導入である。

## 追加メモ: forward stability の結果（2026-04-15）
- `exp_012` と `exp_013` の degree=2 候補は多くのクラスタで不安定だった一方、`exp_014_degree1_finite_thresh_0_05_forward` は全クラスタで安定だった。
- したがって現時点の最終採用候補は `FiniteDifference + degree=1 + threshold=0.05` とし、degree=2 は補助的比較モデルとして扱う。

## 追加メモ: NODE / OT の結果（2026-04-15）
- NODE に covariance loss を入れた `exp_015_node_covloss_0_1` と `exp_016_node_covloss_0_5` は、SINDy 側の項数を大きく減らし、EMD も baseline より改善した。
- `cov_loss_weight=0.1` は `EMD=0.4676`, `scTRAM=0.0239`, `sindy_total_nonzero_terms=58` でバランスが良い。
- `cov_loss_weight=0.5` は `EMD=0.4658` とやや良い一方、`scTRAM=0.0212` と少し下がるため、やや強めの正則化として扱う。
- OT の `sinkhorn_eps=0.05` は中間的で、`sinkhorn_eps=0.5` は過平滑化寄りになり `scTRAM` が悪化した。
- したがって NODE 側は `cov_loss_weight=0.1` を第一候補、OT 側は `sinkhorn_eps=0.05` 近辺を比較候補として扱う。

## 採用候補一覧（現時点）
- SINDy 主式: `exp_014_degree1_finite_thresh_0_05_forward`
  - 理由: 全クラスタで forward stable、解釈性が高い
- SINDy 補助式: `SmoothedFiniteDifference + threshold=0.05 + degree=2`
  - 理由: 説明力は高いが、一部クラスタで不安定
- NODE 主候補: `exp_015_node_covloss_0_1`
  - 理由: EMD 改善と scTRAM のバランスが良い
- NODE 保守候補: `exp_016_node_covloss_0_5`
  - 理由: EMD はやや良いが、scTRAM は少し低い
- OT 主候補: `exp_017_ot_eps_0_05`
  - 理由: 中間的な平滑化でバランスがよい
- OT 保守候補: `exp_018_ot_eps_0_5`
  - 理由: 過平滑化寄りだが比較用として保持

## 追加メモ: NODE / OT の結果（2026-04-15）
- NODE に covariance loss を入れた `exp_015_node_covloss_0_1` と `exp_016_node_covloss_0_5` は、SINDy 側の項数を大きく減らし、EMD も baseline より改善した。
- `cov_loss_weight=0.1` は `EMD=0.4676`, `scTRAM=0.0239`, `sindy_total_nonzero_terms=58` でバランスが良い。
- `cov_loss_weight=0.5` は `EMD=0.4658` とやや良い一方、`scTRAM=0.0212` と少し下がるため、やや強めの正則化として扱う。
- OT の `sinkhorn_eps=0.05` は中間的で、`sinkhorn_eps=0.5` は過平滑化寄りになり `scTRAM` が悪化した。
- したがって NODE 側は `cov_loss_weight=0.1` を第一候補、OT 側は `sinkhorn_eps=0.05` 近辺を比較候補として扱う。

## 追加メモ: MMD / SWD / SDE / Unbalanced OT / Trapping の結果（2026-04-15）
- `MMD` は `exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` で比較済みで、`exp_019` の方が `EMD` と `scTRAM` のバランスがよかった。
- `Sliced-Wasserstein` は `exp_023_node_swd_0_1` と `exp_024_node_swd_0_5` で比較済みで、`0.1` は連続性寄り、`0.5` は EMD 寄りの傾向だった。
- `unbalanced OT` は `exp_025_unbalanced_ot_eps_0_05` と `exp_026_unbalanced_ot_eps_0_05_regm_2` を比較済みで、`reg_m=1.0` が第一候補になった。
- `Trapping SINDy` は `exp_027_trapping_sindy_degree1` と `exp_028_trapping_sindy_degree2` を比較済みで、degree=1 は安定、degree=2 は forward stability を満たせなかった。
- `SDE` は `exp_029_node_sde` と `exp_030_node_sde_strong` を比較済みで、`sde_diffusion_mean` / `sde_diffusion_std` を使って drift / diffusion の寄与が確認できた。

## SDE の推奨条件
- `exp_029_node_sde`
  - 理由: diffusion の寄与がやや強く、stochasticity を見たいときの基準候補
  - 指標: `sde_diffusion_mean=0.0361`, `sde_diffusion_std=0.0880`
- `exp_030_node_sde_strong`
  - 理由: diffusion をより抑えた比較候補
  - 指標: `sde_diffusion_mean=0.0320`, `sde_diffusion_std=0.0265`
- SDE の主な評価軸:
  - `EMD`
  - `scTRAM`
  - `sctram_local_continuity`
  - `sctram_sequential_emd`
  - `sde_diffusion_mean`
  - `sde_diffusion_std`
- drift / diffusion の見方:
  - drift は平均軌道の追従性
  - diffusion は分散や不確実性の表現
  - `sde_diffusion_std` が大きいほど stochasticity が強い傾向

## まだ残っている未検討項目
- `SDE / generative model` の本格化
- `DFM`
- `Trapping SINDy` のさらなる微調整
- `Sliced-Wasserstein` の weight 微調整
- `unbalanced OT` の細かな感度確認

## 現在の到達点
- 短期 1〜2 はほぼ完了し、短期 3「モデル選択基準導入」も forward stability を含めて完了した。
- その後、NODE / OT 側の分布ロス導入に進み、現在はその比較も一通り終えて採用候補が見えている。
- 優先度中の残タスクとして `unbalanced OT` を次に検討し、その後に `Trapping SINDy` を進める。
- 次は `scTRAM` 改善指標と `Sliced-Wasserstein` の比較を詰める段階に入る。
- `MMD` は実施済みで、`Sliced-Wasserstein` と `SDE` の比較が次の残タスクである。

### 優先順位
- 優先度高:
  1. `scTRAM` 指標の改善
  2. `Sliced-Wasserstein`
- 優先度中:
  3. `Trapping SINDy` / 厳密制約
  4. `unbalanced OT`
- 現状メモ:
  - `Trapping SINDy` は先に実装フックを入れ、次に trapping penalty の感度を見る段階
  - `unbalanced OT` はその後に続けて検討する
- 優先度低:
  5. `DFM`
  6. `SDE / generative model`
- 現状メモ:
  - `MMD` は優先度高として既に実施済み
  - `Sliced-Wasserstein` はまだ未実施

### 追加メモ: NODE / OT の結果（2026-04-15）
- NODE に covariance loss を入れた `exp_015_node_covloss_0_1` と `exp_016_node_covloss_0_5` は、SINDy 側の項数を大きく減らし、EMD も baseline より改善した。
- `cov_loss_weight=0.1` は `EMD=0.4676`, `scTRAM=0.0239`, `sindy_total_nonzero_terms=58` でバランスが良い。
- `cov_loss_weight=0.5` は `EMD=0.4658` とやや良い一方、`scTRAM=0.0212` と少し下がるため、やや強めの正則化として扱う。
- OT の `sinkhorn_eps=0.05` は中間的で、`sinkhorn_eps=0.5` は過平滑化寄りになり `scTRAM` が悪化した。
- したがって NODE 側は `cov_loss_weight=0.1` を第一候補、OT 側は `sinkhorn_eps=0.05` 近辺を比較候補として扱う。
- なお、優先度高として挙げていた `MMD / Sliced-Wasserstein` は、現時点では `MMD` を NODE の追加損失として実装・実験済みで、`Sliced-Wasserstein` は未実装・未実験である。
- `MMD` の結果は `exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` で確認しており、`exp_019` の方が `EMD` と `scTRAM` のバランスがよかった。
- したがって、優先度高のうち `MMD` は実施済み、`Sliced-Wasserstein` は未検討として残っている。

### 採用候補一覧（現時点）
- SINDy 主式: `exp_014_degree1_finite_thresh_0_05_forward`
  - 理由: 全クラスタで forward stable、解釈性が高い
- SINDy 補助式: `SmoothedFiniteDifference + threshold=0.05 + degree=2`
  - 理由: 説明力は高いが、一部クラスタで不安定
- NODE 主候補: `exp_015_node_covloss_0_1`
  - 理由: EMD 改善と scTRAM のバランスが良い
- NODE 保守候補: `exp_016_node_covloss_0_5`
  - 理由: EMD はやや良いが、scTRAM は少し低い
- OT 主候補: `exp_017_ot_eps_0_05`
  - 理由: 中間的な平滑化でバランスがよい
- OT 保守候補: `exp_018_ot_eps_0_5`
  - 理由: 過平滑化寄りだが比較用として保持
- MMD 主候補: `exp_019_node_mmd_0_1`
  - 理由: covariance loss と比べて、分布保持の追加損失として比較済み
- MMD 保守候補: `exp_020_node_mmd_0_5`
  - 理由: 強めの分布整合で、比較用として保持
- Sliced-Wasserstein 主候補: `exp_021_node_swd_0_1`
  - 理由: covariance / MMD と並べて比較するための残タスク
- Sliced-Wasserstein 保守候補: `exp_022_node_swd_0_5`
  - 理由: 強めの射影分布整合で、比較用として保持

### 最終版サマリ
- SINDy: `FiniteDifference + degree=1 + threshold=0.05` を主採用候補とする。
- NODE: `cov_loss_weight=0.1` を主候補とする。
- OT: `sinkhorn_eps=0.05` を主候補とする。
- `MMD` は NODE の追加損失として実施済みで、`exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` を比較済みである。
- `SDE` は NODE の拡張として実装フックを追加済みで、`sde_diffusion_mean` / `sde_diffusion_std` を含めて drift / diffusion の寄与を評価する。
- `Sliced-Wasserstein` は未実施の残タスクであり、次の優先実験として残してある。

## まだ残っている未検討項目
- `unbalanced OT`
- `Trapping SINDy` / 厳密制約
- `DFM`
- `SDE / generative model`
- `MMD` は実施済みで、`Sliced-Wasserstein` が未実施の残タスクである。
- `MMD` は実施済みで、`Sliced-Wasserstein` が未実施の残タスクである。
- `MMD` は実施済みで、`Sliced-Wasserstein` が未実施の残タスクである。

### 最終サマリ
- SINDy は `FiniteDifference + degree=1 + threshold=0.05` を主採用候補とし、全クラスタで forward stable である。
- NODE は `cov_loss_weight=0.1` が主候補、`0.5` が保守候補である。
- OT は `sinkhorn_eps=0.05` が主候補、`0.5` が比較候補である。
- `MMD` は NODE の追加損失として実施済みで、`exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` を比較済みである。
- `Sliced-Wasserstein` は未実施の残タスクであり、次の優先実験として残してある。

### まだ残っている未検討項目
- `unbalanced OT`
- `Sliced-Wasserstein`
- `Trapping SINDy` / 厳密制約
- `DFM`
- `SDE / generative model`

## 追加メモ: NODE / OT の結果（2026-04-15）
- NODE に covariance loss を入れた `exp_015_node_covloss_0_1` と `exp_016_node_covloss_0_5` は、SINDy 側の項数を大きく減らし、EMD も baseline より改善した。
- `cov_loss_weight=0.1` は `EMD=0.4676`, `scTRAM=0.0239`, `sindy_total_nonzero_terms=58` でバランスが良い。
- `cov_loss_weight=0.5` は `EMD=0.4658` とやや良い一方、`scTRAM=0.0212` と少し下がるため、やや強めの正則化として扱う。
- OT の `sinkhorn_eps=0.05` は中間的で、`sinkhorn_eps=0.5` は過平滑化寄りになり `scTRAM` が悪化した。
- したがって NODE 側は `cov_loss_weight=0.1` を第一候補、OT 側は `sinkhorn_eps=0.05` 近辺を比較候補として扱う。
- なお、優先度高として挙げていた `MMD / Sliced-Wasserstein` は、現時点では `MMD` を NODE の追加損失として実装・実験済みで、`Sliced-Wasserstein` は未実装・未実験である。
- `MMD` の結果は `exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` で確認しており、`exp_019` の方が `EMD` と `scTRAM` のバランスがよかった。
- したがって、優先度高のうち `MMD` は実施済み、`Sliced-Wasserstein` は未検討として残っている。
- なお、優先度高として挙げていた `MMD / Sliced-Wasserstein` は、現時点では `MMD` を NODE の追加損失として実装・実験済みで、`Sliced-Wasserstein` は未実装・未実験である。
- `MMD` の結果は `exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` で確認しており、`exp_019` の方が `EMD` と `scTRAM` のバランスがよかった。
- したがって、優先度高のうち `MMD` は実施済み、`Sliced-Wasserstein` は未検討として残っている。

## 採用候補一覧（現時点）
- SINDy 主式: `exp_014_degree1_finite_thresh_0_05_forward`
  - 理由: 全クラスタで forward stable、解釈性が高い
- SINDy 補助式: `SmoothedFiniteDifference + threshold=0.05 + degree=2`
  - 理由: 説明力は高いが、一部クラスタで不安定
- NODE 主候補: `exp_015_node_covloss_0_1`
  - 理由: EMD 改善と scTRAM のバランスが良い
- NODE 保守候補: `exp_016_node_covloss_0_5`
  - 理由: EMD はやや良いが、scTRAM は少し低い
- OT 主候補: `exp_017_ot_eps_0_05`
  - 理由: 中間的な平滑化でバランスがよい
- OT 保守候補: `exp_018_ot_eps_0_5`
  - 理由: 過平滑化寄りだが比較用として保持
- MMD 主候補: `exp_019_node_mmd_0_1`
  - 理由: covariance loss と比べて、分布保持の追加損失として比較済み
- MMD 保守候補: `exp_020_node_mmd_0_5`
  - 理由: 強めの分布整合で、比較用として保持

## 最終版サマリ
- SINDy: `FiniteDifference + degree=1 + threshold=0.05` を主採用候補とする。
- NODE: `cov_loss_weight=0.1` を主候補とする。
- OT: `sinkhorn_eps=0.05` を主候補とする。

## まだ残っている未検討項目
- `unbalanced OT`
- `MMD / Sliced-Wasserstein`
- `scTRAM` 指標の改善
- `Trapping SINDy` / 厳密制約
- `DFM`
- `SDE / generative model`

### 優先順位
- 優先度高:
  1. `scTRAM` 指標の改善
  2. `Sliced-Wasserstein`
- 優先度中:
  3. `unbalanced OT`
  4. `Trapping SINDy` / 厳密制約
- 優先度低:
  5. `DFM`
  6. `SDE / generative model`
- 現状メモ:
  - `MMD` は優先度高として既に実施済み
  - `Sliced-Wasserstein` はまだ未実施
- 現状メモ:
  - `MMD` は優先度高として既に実施済み
  - `Sliced-Wasserstein` はまだ未実施

## 現在の到達点
- 短期 1〜2 はほぼ完了し、短期 3「モデル選択基準導入」も forward stability を含めて完了した。
- その後、NODE / OT 側の分布ロス導入に進み、現在はその比較も一通り終えて採用候補が見えている。

### 最終サマリ
- SINDy は `FiniteDifference + degree=1 + threshold=0.05` を主採用候補とし、全クラスタで forward stable である。
- NODE は `cov_loss_weight=0.1` が主候補、`0.5` が保守候補である。
- OT は `sinkhorn_eps=0.05` が主候補、`0.5` が比較候補である。
- `MMD` は NODE の追加損失として実施済みで、`exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` を比較済みである。
- `Sliced-Wasserstein` は未実施の残タスクであり、次の優先実験として残してある。

### まだ残っている未検討項目
- `unbalanced OT`
- `Sliced-Wasserstein`
- `Trapping SINDy` / 厳密制約
- `DFM`
- `SDE / generative model`

## 追加メモ: NODE / OT の結果（2026-04-15）
- NODE に covariance loss を入れた `exp_015_node_covloss_0_1` と `exp_016_node_covloss_0_5` は、SINDy 側の項数を大きく減らし、EMD も baseline より改善した。
- `cov_loss_weight=0.1` は `EMD=0.4676`, `scTRAM=0.0239`, `sindy_total_nonzero_terms=58` でバランスが良い。
- `cov_loss_weight=0.5` は `EMD=0.4658` とやや良い一方、`scTRAM=0.0212` と少し下がるため、やや強めの正則化として扱う。
- OT の `sinkhorn_eps=0.05` は中間的で、`sinkhorn_eps=0.5` は過平滑化寄りになり `scTRAM` が悪化した。
- したがって NODE 側は `cov_loss_weight=0.1` を第一候補、OT 側は `sinkhorn_eps=0.05` 近辺を比較候補として扱う。
- なお、優先度高として挙げていた `MMD / Sliced-Wasserstein` は、現時点では `MMD` を NODE の追加損失として実装・実験済みで、`Sliced-Wasserstein` は未実装・未実験である。
- `MMD` の結果は `exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` で確認しており、`exp_019` の方が `EMD` と `scTRAM` のバランスがよかった。
- したがって、優先度高のうち `MMD` は実施済み、`Sliced-Wasserstein` は未検討として残っている。

## 採用候補一覧（現時点）
- SINDy 主式: `exp_014_degree1_finite_thresh_0_05_forward`
  - 理由: 全クラスタで forward stable、解釈性が高い
- SINDy 補助式: `SmoothedFiniteDifference + threshold=0.05 + degree=2`
  - 理由: 説明力は高いが、一部クラスタで不安定
- NODE 主候補: `exp_015_node_covloss_0_1`
  - 理由: EMD 改善と scTRAM のバランスが良い
- NODE 保守候補: `exp_016_node_covloss_0_5`
  - 理由: EMD はやや良いが、scTRAM は少し低い
- OT 主候補: `exp_017_ot_eps_0_05`
  - 理由: 中間的な平滑化でバランスがよい
- OT 保守候補: `exp_018_ot_eps_0_5`
  - 理由: 過平滑化寄りだが比較用として保持
- MMD 主候補: `exp_019_node_mmd_0_1`
  - 理由: covariance loss と比べて、分布保持の追加損失として比較済み
- MMD 保守候補: `exp_020_node_mmd_0_5`
  - 理由: 強めの分布整合で、比較用として保持

## 最終版サマリ
- SINDy: `FiniteDifference + degree=1 + threshold=0.05` を主採用候補とする。
- NODE: `cov_loss_weight=0.1` を主候補とする。
- OT: `sinkhorn_eps=0.05` を主候補とする。

## まだ残っている未検討項目
- `unbalanced OT`
- `MMD / Sliced-Wasserstein`
- `scTRAM` 指標の改善
- `Trapping SINDy` / 厳密制約
- `DFM`
- `SDE / generative model`

### 優先順位
- 優先度高:
  1. `scTRAM` 指標の改善
  2. `MMD / Sliced-Wasserstein`
- 優先度中:
  3. `unbalanced OT`
  4. `Trapping SINDy` / 厳密制約
- 優先度低:
  5. `DFM`
  6. `SDE / generative model`


## 現在の到達点
- 短期 1〜2 はほぼ完了し、短期 3「モデル選択基準導入」も forward stability を含めて完了した。
- その後、NODE / OT 側の分布ロス導入に進み、現在はその比較も一通り終えて採用候補が見えている。

### 最終サマリ
- SINDy は `FiniteDifference + degree=1 + threshold=0.05` を主採用候補とし、全クラスタで forward stable である。
- NODE は `cov_loss_weight=0.1` が主候補、`0.5` が保守候補である。
- OT は `sinkhorn_eps=0.05` が主候補、`0.5` が比較候補である。
- `MMD` は NODE の追加損失として実施済みで、`exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` を比較済みである。
- `Sliced-Wasserstein` は未実施の残タスクであり、次の優先実験として残してある。

### まだ残っている未検討項目
- `unbalanced OT`
- `Sliced-Wasserstein`
- `Trapping SINDy` / 厳密制約
- `DFM`
- `SDE / generative model`

目次
1. 高レベル方針
2. ディレクトリ構成
3. 実験設定 (config) スキーマ
4. 実験ランの出力規約（必須ファイル）
5. 評価指標 (metrics)
6. 推奨実験群（まず自動で回す／手動で優先）
7. 実行フロー（初回）
8. 比較フロー（差分解析）
9. 運用チェックリスト
10. 将来的拡張案 / 備考

----------------------------------------------------------------
1. 高レベル方針
- すべての実験は config (YAML/JSON) を一意に持ち、`experiments/runs/{name}_{timestamp}/` に結果を保存する。
- 実験ランは必ずコードスナップショット（または git HEAD + unstaged 差分）と config のコピーを保存する。
- 各ランは機械可読な `metrics.json` と、SINDy 方程式テキスト、代表図（UMAP, 代表軌道）を出力する。
- 実験を比較する際は `metrics.json` を基準に表形式で差分を確認し、SINDy 方程式のテキスト差分も併せてチェックする。

----------------------------------------------------------------
2. 推奨ディレクトリ構成
(プロジェクトルートから)
- `neural_ode_ot/`
  - `train_timeseries_uncertainty_v11.py`   ← トレーニング/解析エントリ
  - `experiments/`
    - `configs/`                            ← 各実験の YAML 設定ファイル
      - `exp_001_baseline.yaml`
      - `exp_002_sindy_smoothed_diff.yaml`
      - ...
    - `runs/`                               ← 実行結果保存ディレクトリ（自動生成）
      - `exp_001_baseline_20260414_120000/`
        - `config.yaml`                     ← 実行時の config コピー
        - `git_info.json`                   ← HEAD と未コミット差分
        - `metrics.json`                    ← 評価指標
        - `sindy_equations.txt`             ← SINDy 方程式（要解析）
        - `plots/`                          ← 保存された図 (UMAP, trajectories, diagnostics)
        - `run.log`, `run.err.log`          ← 実行ログ
    - `tools/`
      - `run_experiment.py`                 ← 軽量ランナー (config -> run)
      - `compare_experiments.py`            ← 比較ツール

----------------------------------------------------------------
3. 実験設定 (config) スキーマ（必須フィールド）
各 config は YAML を推奨。主なフィールド:
- `name`: 実験名 (例: `exp_001_baseline`)
- `notes`: 簡単なメモ
- `seed`: 乱数種
- `data`:
  - `gtex_all_h5ad`: path
  - `gtex_brain_h5ad`: path
  - `use_demo`: true/false
- `sindy`:
  - `threshold`: float (STLSQ の閾値)
  - `degree`: int (Poly degree)
  - `differentiation`: "FiniteDifference" | "SmoothedFiniteDifference" | "Spline"
  - `alpha`: float (Tikhonov)
  - `feature_standardize`: true/false
- `node`:
  - `use_covariance_loss`: true/false
  - `cov_loss_weight`: float
- `ot`:
  - `sinkhorn_eps`: float
  - `unbalanced`: true/false
- `training`:
  - `autoencoder_pretrain_epochs`: int
  - `autoencoder_finetune_epochs`: int
  - `node_training_steps`: int
  - `mc_dropout_samples`: int
  - `t_continuous_steps`: int
- `outputs`:
  - `save_equations`: true/false
  - `save_plots`: true/false
  - `save_metrics`: true/false
  - `keep_code_snapshot`: true/false

（config のテンプレートは `experiments/configs/` に置く）

----------------------------------------------------------------
4. 実験ランの出力規約（各ランが必ず保存すること）
- `config.yaml` : 実行時の設定（コピー）
- `git_info.json` : {"git_hash": "...", "git_uncommitted_files": [...]}
- `metrics.json` : 評価指標（下節参照）
- `sindy_equations.txt` : SINDy の print 出力（人間可読）
- `plots/` : UMAP, representative trajectories, diagnostics (PNG)
- `run.log` / `run.err.log` : stdout / stderr のログ
- （推奨）`code_snapshot.tar.gz` : 実行時の主要スクリプト一式（オプション）

----------------------------------------------------------------
5. 評価指標 (metrics.json の推奨キー)
- モデル性能:
  - `EMD` : float (Wasserstein / Earth Mover's Distance)
  - `smoothness` : float (二階差分の L2 等)
  - `scTRAM` : float (改良版を推奨: sequential k-NN overlap / sequential EMD 等)
- SINDy 指標:
  - `sindy_total_nonzero_terms` : int
  - `sindy_max_coeff_abs` : float
  - `sindy_cluster_{k}_r2` : float
  - `sindy_cluster_{k}_nonzero` : int
  - `sindy_cluster_{k}_max_coeff` : float
- NODE / OT 指標:
  - `node_covariance_norm_mean` : float (任意、covariance 診断)
  - `ot_sinkhorn_eps` : float (実験で用いた値の記録)
- その他:
  - `forward_simulation_bounded` : bool (SINDy 方程式を統合して発散しないか)
  - `notes` : string

必ず JSON 形式で保存し、`experiments/tools/compare_experiments.py` で読み込めること。

----------------------------------------------------------------
6. 推奨実験群（まず自動で回す／手動で優先）
短期（数日〜1週） — 優先度高
- 現在は短期 1〜2 の比較実験をほぼ終え、短期 3「モデル選択基準導入」の仕上げ段階にいる。
- 具体的には、`threshold` / `alpha` / `degree` の比較に加えて `forward stability` を採用判定に使う段階である。
1. `exp_001_baseline`:
   - 現行コードの再現。比較基準として必須。
2. `exp_002_sindy_smoothed_diff`:
   - SINDy の微分法を `SmoothedFiniteDifference` に変更。
3. `exp_003_sindy_thresh_sweep`:
   - STLSQ threshold をグリッドでスイープ（0.01,0.02,0.05,0.1,0.2,0.5）。各ランは別 config。
4. `exp_004_sindy_degree1`:
   - Polynomial degree = 1（線形項のみ）

中期（1〜3 週）
5. `exp_005_sindy_ridge`:
   - STLSQ の代替: ElasticNet / Ridge（L2強化）で大きな係数を抑える。
6. `exp_006_node_cov_loss`:
   - NODE 学習に共分散差の L2 ロスを追加 (cov_loss_weight を走査)。
7. `exp_007_ot_eps_sweep`:
   - OT の sinkhorn epsilon をグリッドで試す（0.01,0.05,0.1,0.5）

長期（1〜2 ヶ月）
8. `exp_008_sindy_lyapunov`:
   - Lyapunov ペナルティ（Trapping SINDy）を導入して発散を抑制。
9. `exp_009_dfm`:
   - Delay Flow Matching（DFM）導入検証（または time-lagged features の簡易実験）。
10. `exp_010_sde_generative`:
   - CNF / Neural SDE を使った分布再現性の検証（大きな改修）。

----------------------------------------------------------------
7. 実行フロー（初回）
1) 実験ランナーを用意する:
   - 実行: `python experiments/tools/run_experiment.py --config experiments/configs/exp_001_baseline.yaml`
   - または直接エントリを呼ぶ: `python train_timeseries_uncertainty_v11.py --config experiments/configs/exp_001_baseline.yaml --out_dir experiments/runs/exp_001_YYYYMMDD_HHMMSS`
2) ランナーは自動で `experiments/runs/{name}_{timestamp}` を作成し、ログと成果物を格納する。
3) 実行完了後、`experiments/runs/.../metrics.json` と `sindy_equations.txt`、プロット類を確認する。

注意:
- `train_timeseries_uncertainty_v11.py` は `--config` と `--out_dir` を受け取り、該当ディレクトリに出力すること。
- ランナーは stdout/stderr を `run.log` / `run.err.log` にキャプチャする。失敗時は `run.err.log` を最初に確認。

----------------------------------------------------------------
8. 比較フロー（差分解析）
- 実験の集約表示:
  - `python experiments/tools/compare_experiments.py experiments/runs/exp_001_* experiments/runs/exp_002_*`
  - 結果はターミナルに表形式で出力される。`--output summary.csv` で CSV 保存可能。
- ペア比較:
  - `python experiments/tools/compare_experiments.py experiments/runs/exp_001_* experiments/runs/exp_002_* --pairs exp_001_baseline_2026... exp_002_...`
  - 指定した 2 run の差 (Δ) を数値メトリクスで出力。
- SINDy 方程式差分:
  - `python experiments/tools/compare_experiments.py ... --diff`
  - 最初の 2 run の `sindy_equations.txt` を unified diff で表示。

推奨比較ペア（例）
- 1 vs 2: 差分は微分の違い（Smoothed FD の効果）
- 1 vs 4: ライブラリ縮小 (degree 2 -> 1) の効果
- 2 vs 3: 微分法が同じで threshold の影響を比較
- 1 vs 6/7: NODE の分布ロスが scTRAM にどう寄与するか

----------------------------------------------------------------
9. 運用チェックリスト（必須）
事前:
- [ ] `experiments/configs/` に config を作成した
- [ ] 実行前に git の未保存差分をコミット or stash した（再現性確保のため推奨）
実行時:
- [ ] `run_experiment.py` を使って run を作成した
- [ ] `run_dir/config.yaml` が保存されている
- [ ] `run_dir/metrics.json` がある
ポスト処理:
- [ ] `compare_experiments.py` で baseline と比較した
- [ ] SINDy 方程式で極端な大きな係数や多項を確認した
- [ ] forward-simulation で発散チェックを行った（必要に応じて `forward_simulation_bounded` を手動で確認）

----------------------------------------------------------------
10. 将来的拡張案 / 備考
- 自動ハイパーパラメータ探索:
  - SINDy threshold/alpha、OT epsilon、NODE cov_weight を自動グリッド/ベイズ最適化で走らせる wrapper を追加する。
- ロギング・可視化:
  - W&B / MLflow の導入で実験追跡を中央管理すると便利（現状はローカルファイル管理で十分）。
- Trapping SINDy の実装:
  - 制約付き最適化（cvxpy 等）や Lyapunov ペナルティの導入は大きな改善余地があるが実装コストが高い。実験として段階的に導入する。
- DFM 実装:
  - まずは time-lagged features を用いた簡易実験で効果を確認し、その後論文実装の取り込みを検討する。
- 自動化・比較:
  - 結果の採用候補は `SINDy=exp_014`, `NODE=exp_015`, `OT=exp_017` を基準に、必要時のみ保守候補を比較する。
  - 未検討項目は `unbalanced OT`, `Trapping SINDy`, `DFM`, `SDE / generative model` である。
- 最終サマリ:
  - SINDy は `FiniteDifference + degree=1 + threshold=0.05` を主採用候補とし、全クラスタで forward stable である。
  - NODE は `cov_loss_weight=0.1` が主候補、`0.5` が保守候補である。
  - OT は `sinkhorn_eps=0.05` が主候補、`0.5` が比較候補である。
  - `MMD` は NODE の追加損失として実施済みで、`exp_019_node_mmd_0_1` と `exp_020_node_mmd_0_5` を比較済みである。
  - `Sliced-Wasserstein` は未実施の残タスクとして残してある。
  - `SDE` は NODE のアナロジーとして比較的導入しやすく、最小実装として drift / diffusion の比較を行う。
  - `Trapping SINDy` は優先度中の先頭に置き、`forward stability` よりさらに厳しい安定性制約として先に検討する。
  - `unbalanced OT` はその後に続けて検討する。

### Trapping SINDy の実行コマンド
```/dev/null/run_trapping_sindy.sh#L1-6
pixi run python experiments/tools/run_experiment.py --config experiments/configs/exp_027_trapping_sindy_degree1.yaml
pixi run python experiments/tools/run_experiment.py --config experiments/configs/exp_028_trapping_sindy_degree2.yaml
pixi run python experiments/tools/compare_experiments.py experiments/runs/exp_* --output experiments/summary.csv
```

### Trapping SINDy の実行コマンド
```/dev/null/run_trapping_sindy.sh#L1-6
pixi run python experiments/tools/run_experiment.py --config experiments/configs/exp_027_trapping_sindy_degree1.yaml
pixi run python experiments/tools/run_experiment.py --config experiments/configs/exp_028_trapping_sindy_degree2.yaml
pixi run python experiments/tools/compare_experiments.py experiments/runs/exp_* --output experiments/summary.csv
```

### unbalanced OT の実行コマンド
```/dev/null/run_unbalanced_ot.sh#L1-5
pixi run python experiments/tools/run_experiment.py --config experiments/configs/exp_025_unbalanced_ot_eps_0_05.yaml
pixi run python experiments/tools/run_experiment.py --config experiments/configs/exp_026_unbalanced_ot_eps_0_05_regm_2.yaml
pixi run python experiments/tools/compare_experiments.py experiments/runs/exp_* --output experiments/summary.csv
```

----------------------------------------------------------------
付録: すぐ使える実行コマンド例
- ベースライン実行:
  - `python experiments/tools/run_experiment.py --config experiments/configs/exp_001_baseline.yaml`
- SINDy 微分法比較を手で実行:
  - `python experiments/tools/run_experiment.py --config experiments/configs/exp_002_sindy_smoothed_diff.yaml`
- 結果比較:
  - `python experiments/tools/compare_experiments.py experiments/runs/exp_001_* experiments/runs/exp_002_* --diff`

----------------------------------------------------------------
最後に
- この実験計画書は「実験の差分比較性」と「再現性」を最優先に設計しています。
- まずは A (軽量ランナー) と `train_timeseries_uncertainty_v11.py` の CLI 化を完了させ、短期の SINDy 微分法/閾値スイープを回して結果を観察してください。
- 実行結果が揃ったら私に知らせてください。比較表の解析・最適モデル選択（AIC/BIC + forward stability）や、Lyapunov ペナルティ導入のための次段階実装を提案します。