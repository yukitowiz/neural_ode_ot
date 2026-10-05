# Neural ODE 軌跡推定のシミュレーション・安定性評価コード

## 結論

**RKHS を新しい主モデルとして実装する必要はありません。**

現在の Neural ODE を主モデルとして検証するなら、比較対象は次の3つで十分です。

1. **Cubic smoothing spline**  
   単純な遺伝子別平滑化で同等の結果が出ないかを確認する。
2. **Matérn Gaussian process**  
   Gap 内で不確実性が広がる統計モデルとの比較に使う。
3. **ODE block を除いた MLP / encoder-decoder**  
   Neural ODE の改善が ODE dynamics 自体によるのかを確認する。

Matérn GP は、カーネルによる RKHS 的な比較を実質的に含む。特に Matérn の $\nu$ は関数の滑らかさを制御し、`GaussianProcessRegressor` は予測平均と標準偏差を返せる。したがって、**理論検証用の完全な design-aware RKHS を別途構築しなくても、Matérn GP を統計的な監査 baseline として使えば当面は十分**である。

---

# Python コード

S：Ground-truth simulation と U：Uncertainty / stability を一通り実行するコードは、次のファイルにまとめる。

```text
neural_ode_simulation_benchmark.py
```

コードには以下を含める。

## シミュレーションデータ

- Smooth sigmoid trajectory
- Gaussian bump
- Piecewise smooth trajectory
- 既知の非線形 ODE から生成した trajectory
- 複数遺伝子の mixed trajectory
- Uniform sampling
- Clustered sampling
- BrainSpan＋GTEx-like sampling
- 任意幅の完全非観測 gap
- Heteroscedastic noise
- Gene-specific dataset offset
- Dataset-specific multiplicative scale

## 比較モデル

- Cubic smoothing spline
- Matérn Gaussian process
- 簡易 multi-output Neural ODE
- 既存 Neural ODE を接続するための `ExistingModelAdapter`

Spline の実装には `UnivariateSpline` を用いる。これは現在の SciPy では legacy 扱いだが、平滑化係数と cubic spline を簡潔に制御できるため、監査用 baseline として利用できる。将来的には `make_splrep` 系へ置換可能である。

付属 Neural ODE は `torchdiffeq.odeint` を使用する。`torchdiffeq` は PyTorch 上で微分可能な ODE solver を提供し、adjoint 法も利用できる。Neural ODE は hidden-state derivative を neural network で表し、ODE solver を介して連続 trajectory を生成する。

---

# 実行方法

## 必要なパッケージ

```bash
pip install numpy pandas scipy scikit-learn matplotlib
```

付属 Neural ODE も実行する場合は、次を追加する。

```bash
pip install torch torchdiffeq
```

すでにプロジェクト側に Neural ODE がある場合、付属 Neural ODE は使わず、既存モデルを adapter に接続する。

## Spline・GP の動作確認

```bash
python neural_ode_simulation_benchmark.py \
  --output results_quick \
  --models spline gp \
  --n-genes 8 \
  --n-samples 80 \
  --quick \
  --gap-sweep \
  --gap-replicates 2
```

## 本番に近いシミュレーション

```bash
python neural_ode_simulation_benchmark.py \
  --output results_main \
  --models spline gp neural_ode \
  --n-genes 24 \
  --n-samples 160 \
  --family mixed \
  --design brainspan_gtex_like \
  --gap-width 0.15 \
  --noise-sd 0.12 \
  --gap-sweep \
  --gap-replicates 20
```

## Random-seed ensemble

```bash
python neural_ode_simulation_benchmark.py \
  --output results_seed \
  --models neural_ode spline gp \
  --seed-ensemble-model neural_ode \
  --n-genes 24 \
  --n-samples 160
```

デフォルトは10 seedsとする。論文用には `BenchmarkConfig.n_seed_models` を20以上に変更する。

出力：

```text
neural_ode_seed_ensemble.npz
neural_ode_seed_coverage.csv
```

評価内容：

- Seed間平均軌跡
- Seed間標準偏差
- 95% ensemble interval
- 全年齢 coverage
- Gap内 coverage
- Interval width
- Error–uncertainty correlation

## Donor/sample bootstrap

```bash
python neural_ode_simulation_benchmark.py \
  --output results_bootstrap \
  --models neural_ode spline gp \
  --bootstrap-model neural_ode \
  --n-genes 24 \
  --n-samples 160
```

出力：

```text
neural_ode_bootstrap.npz
neural_ode_bootstrap_coverage.csv
```

シミュレーションでは観測サンプルを再標本化する。実データに移植するときは、**行単位ではなく donor ID 単位で再標本化**する。

---

# 主な出力

## `core_metrics.csv`

遺伝子・モデルごとに以下を出力する。

- `ISE`
- `GapISE`
- `DISE`

## `trajectory_feature_errors.csv`

- Peak age error
- Turning-point count error
- Adult slope error

## `gap_sweep.csv`

Gap width、replicate、model ごとの平均 GapISE を保存する。

## `gap_scaling_slopes.csv`

次の回帰から推定した $\gamma$ を保存する。

$$
\log(\operatorname{GapISE})
=
\alpha+\gamma\log\Delta+\varepsilon
$$

```text
model, empirical_gamma, intercept
```

## `core_predictions.npz`

以下を保存する。

- Dense time grid
- Ground truth
- 各モデルの予測軌跡

---

# 既存 Neural ODE の接続箇所

コード内の次のクラスを編集する。

```python
class ExistingModelAdapter:
    name = "existing_neural_ode"

    def __init__(self, model_factory):
        self.model_factory = model_factory
        self.model = None

    def fit(self, times, values, seed=0):
        n_genes = values.shape[1]
        self.model = self.model_factory(n_genes, seed)

        self.model.fit(
            times=times,
            expression=values,
            seed=seed,
        )
        return self

    def predict(self, times, return_std=False):
        mean = self.model.predict_trajectory(times)
        return mean, None
```

既存 pipeline が PyTorch Dataset や個別 metadata を必要とする場合は、adapter の引数を次のように拡張する。

```python
def fit(
    self,
    times,
    values,
    seed=0,
    dataset_id=None,
    region_id=None,
    donor_id=None,
    covariates=None,
):
    ...
```

重要なのは、benchmark 側には最終的に次のインターフェースだけを見せることである。

```python
model.fit(times, values, seed)
pred, std = model.predict(dense_times, return_std=True)
```

これにより、シミュレーション生成と評価コードを変更せず、現在のモデルを差し替えられる。

---

# 推奨するシミュレーション条件

## 最小条件

```python
trajectory_family = [
    "smooth",
    "bump",
    "piecewise",
    "ode",
]

sampling_design = [
    "uniform",
    "clustered",
    "brainspan_gtex_like",
]

gap_width = [
    0.03,
    0.06,
    0.10,
    0.15,
    0.22,
    0.30,
]

noise_sd = [
    0.05,
    0.12,
    0.25,
]
```

各条件20 replicatesなら、

$$
4\times3\times6\times3\times20
=
4{,}320
$$

simulation datasetsとなる。

Neural ODE の再学習コストが高い場合は、まず以下に絞る。

- `mixed`
- `brainspan_gtex_like`
- Gap 6段階
- Noise 3段階
- 10 replicates

合計180 datasetsである。

---

# U評価で区別すべき不確実性

## Optimization uncertainty

同じデータで seed のみ変更する。

```python
run_seed_ensemble(...)
```

これは初期値、mini-batch、optimizer による変動を表す。

## Sampling uncertainty

観測サンプルを bootstrap する。

```python
run_bootstrap(...)
```

実データでは donor 単位で bootstrap する。

## Observation-noise uncertainty

同じ真の軌跡と sampling design に対して、noise realization のみを変更する。

```python
for replicate in range(20):
    config.seed = replicate
    dataset = simulate_dataset(config)
```

## Model-specification uncertainty

以下を明示的に変更する。

- Latent dimension
- Autonomous / non-autonomous
- Decoder
- ODE network width
- Regularization
- Solver tolerance
- Age transformation

これらは一つの envelope に混ぜず、種類別に報告する方が解釈しやすい。

---

# RKHS は結局必要か

## 新規の design-aware RKHS モデル

**不要である。**

現時点の目的は、次の三点である。

- Neural ODE の理論的妥当性を検討する。
- Neural ODE の実験的な適用可能範囲を示す。
- Gap 内の過信を検出する。

新しい RKHS モデルを作ると、研究の焦点が「Neural ODE の検証」から「新規統計モデルの開発」にずれる。

## Spline

**必須である。**

Neural ODE が遺伝子ごとの平滑曲線を出しているだけなら、cubic spline で十分な可能性がある。これは最も重要な sanity check である。

## Matérn GP

**ほぼ必須である。**

理由は point prediction ではなく、**gap 内の uncertainty baseline**である。`GaussianProcessRegressor` は予測平均と標準偏差を返し、観測点から離れた場所の不確実性を比較できる。

## Kernel ridge / 明示的 RKHS

**任意である。**

Matérn GP と平均予測が似るため、追加しても主結果が大きく変わらない可能性がある。計算量を減らすなら省略できる。

---

# 最小限必要な比較

最終的には次の4つで十分である。

1. 現在の Neural ODE
2. ODE block を除いた同規模 MLP
3. Cubic smoothing spline
4. Matérn GP

この構成により、次を分離できる。

- Neural network の容量による改善
- Continuous ODE dynamics による改善
- 単純な軌跡平滑化で説明できる部分
- 不確実性評価の妥当性

Spline / GP 部分については、`core_metrics.csv`、`GapISE`、gap-scaling 推定が出力されることを smoke test で確認する。Neural ODE 部分は PyTorch 環境または現在のプロジェクトモデルに接続して使用する。

---

# 参考リンク

- [torchdiffeq: Differentiable ODE solvers with PyTorch](https://github.com/rtqichen/torchdiffeq)
- [GaussianProcessRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html)
- [Matérn kernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html)
- [SciPy UnivariateSpline](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.UnivariateSpline.html)
- [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366)
