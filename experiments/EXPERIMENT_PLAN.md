# 実験計画書 (EXPERIMENT_PLAN.md)
neural_ode_ot プロジェクト — 実験管理と再現ワークフロー
作成日: 2026-04-14
最終更新: 2026-04-15

目的:
- SINDy の過学習抑制、Neural ODE / OT の manifold 保存性 (scTRAM) 改善を系統的に評価する。
- 各実験を「差分で比較」できるようにし、再現性・追跡可能性を担保する運用ルールを定める。
- 実験の仮説、観察、次の打ち手をこのノートに継続記録し、後から比較可能にする。
- 現時点の有力候補は `SmoothedFiniteDifference + threshold=0.05 + degree=2`。
- 次の比較対象は `FiniteDifference + threshold=0.05` と `degree=1` 版、さらに `alpha` の感度確認。

## 追加メモ: 今回の考察（2026-04-14）
- `exp_20260414_231139` を baseline、`exp_20260414_231921` を `SmoothedFiniteDifference` 版として比較した。
- `EMD`, `smoothness`, `scTRAM` はほぼ同じで、平均軌道や大域的な連続性には差が小さい。
- 一方で SINDy の式は `SmoothedFiniteDifference` 版の方が係数の絶対値が大きく、非ゼロ項数も増えた。
- 例として `sindy_max_coeff_abs` は 1.66323 → 2.17776、`sindy_total_nonzero_terms` は 184 → 188 に増加した。
- この差は、微分推定法を変えたことで STLSQ の threshold=0.01 が相対的に弱くなり、過学習寄りの多項式近似が起きた可能性を示唆する。
- したがって次の優先課題は、微分法の比較だけでなく、threshold / alpha / degree の再調整と、forward simulation による安定性確認である。
- まずは短期計画として `SmoothedFiniteDifference` 版で threshold スイープ、続いて degree=1 の比較を行う。
- 必要に応じて、微分法そのものの診断（FiniteDifference と SmoothedFiniteDifference の dX/dt 分布比較）も行う。
- `Spline` は今回の設定では SINDy がほぼ成立しなかったため、現時点では採用候補から外す。

## 追加メモ: threshold sweep の結果（2026-04-15）
- `SmoothedFiniteDifference` を固定したうえで threshold をスイープした。
- `threshold=0.02` はまだ過学習寄りで、`sindy_total_nonzero_terms=315` と非常に多い。
- `threshold=0.05` では `sindy_total_nonzero_terms=194`、`sindy_max_coeff_abs=0.764...` と大きく改善し、現時点で最もバランスが良い候補になった。
- `threshold=0.1` では `sindy_total_nonzero_terms=73` まで減るが、`R^2` が大きく落ちる。
- `threshold=0.2` ではほぼ落としすぎで、一部クラスタの `R^2` が負になった。
- したがって、次の基準候補は `SmoothedFiniteDifference + threshold=0.05` とする。
- `degree=1` は解釈性は高いが、説明力が下がるため補助候補として扱う。
- 今後はこの設定を起点に、`FiniteDifference` との比較、`alpha` の調整、forward stability の確認を進める。

目次
1. 高レベル方針
2. ディレクトリ構成
3. 実験設定 (config) スキーマ
4. 実験ランの出力規約（必須ファイル）
5. 評価指標 (metrics)
6. 推奨実験群（短期〜長期）
7. 実行フロー（run_experiment を使った運用）
8. 比較フロー（compare_experiments を使った運用）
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

## 今回の結果を踏まえた直近の実験順
- 1) `exp_004_sindy_smoothed_thresh_0_05` を主基準として扱う。
- 2) `exp_005_finite_thresh_0_05` と比較して、微分法の違いによる変化を確認する。
- 3) `exp_007_degree1_smoothed_thresh_0_05` を補助候補として確認し、二次項の必要性を判断する。
- 4) `alpha` を 0.01 / 0.05 / 0.1 で振り、係数安定性と項数の変化を確認する。
- 5) forward stability を導入し、発散しないモデルのみを採用候補にする。
- 6) SINDy の安定性が改善したら、その後に NODE / OT 側の分布ロス導入へ進む。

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
- 1 vs 6/7: NODE/OT の分布ロスが scTRAM にどう寄与するか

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