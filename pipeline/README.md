# pipeline/

`train_timeseries_uncertainty_merged_tier4_viz.py` の機能を段階的に分離するための新モジュールです。

## 使い方

```bash
python -m pipeline.main --dry-run
python -m pipeline.main --config config.json
```

## 構成

- `config.py`: dataclass 設定
- `core/`: データ・モデル・損失・OT
- `analysis/`: metrics / clustering / sindy / causal
- `visualization/`: 可視化
- `utils/`: logging / io / validation / constants
- `workflow.py`: 統合パイプライン
- `main.py`: CLI エントリーポイント
