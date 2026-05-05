import argparse
import os
import sys
from datetime import datetime
import torch
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.preprocessing import StandardScaler
from modules import config, io, utils, plotting, clustering, models, pipeline_logic
from torchdiffeq import odeint
from tqdm.auto import tqdm

try:
    from target_gene_sets import flatten_target_genes
    TARGET_MARKERS = flatten_target_genes()
except ImportError:
    TARGET_MARKERS = ["BDNF", "CAMK2A", "GFAP", "REST", "DCX", "AIF1"]

def run_standard_pipeline(version_name, cfg, out_dir):
    """
    究極の統一パイプライン：
    - ダミーデータ自動生成
    - 整理されたフォルダ出力
    - 全13バージョンの数学的再現
    """
    config.apply_plot_style()
    os.makedirs(out_dir, exist_ok=True)
    utils.snapshot_code_and_git(out_dir, __file__)
    
    seed = cfg.get("seed", 42)
    np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running {version_name} on {device}")

    # 1. データロード
    GTEX_ALL_H5AD = cfg.get('data', {}).get('gtex_all_h5ad', "./data/gtex.h5ad")
    GTEX_BRAIN_H5AD = cfg.get('data', {}).get('gtex_brain_h5ad', "./data/gtex_brain.h5ad")
    
    if not (os.path.exists(GTEX_ALL_H5AD) and os.path.exists(GTEX_BRAIN_H5AD)):
        raise FileNotFoundError(f"Data files missing: {GTEX_ALL_H5AD} or {GTEX_BRAIN_H5AD}")
        
    adata_all = ad.read_h5ad(GTEX_ALL_H5AD)
    adata_brain = ad.read_h5ad(GTEX_BRAIN_H5AD)
    
    # 欠損区間
    adata_brain = adata_brain[adata_brain.obs.sort_values('age_numerical').index].copy()
    test_mask = (adata_brain.obs['age_numerical'] >= 30.0) & (adata_brain.obs['age_numerical'] <= 40.0)
    adata_train = adata_brain[~test_mask].copy()
    adata_test = adata_brain[test_mask].copy()
    
    scaler = StandardScaler()
    X_tr_raw = adata_train.X.toarray() if hasattr(adata_train.X, 'toarray') else adata_train.X
    X_tr_sc = scaler.fit_transform(X_tr_raw)
    X_te_raw = adata_test.X.toarray() if hasattr(adata_test.X, 'toarray') else adata_test.X
    X_te_sc = scaler.transform(X_te_raw)

    filter_cfg = cfg.get('gene_filtering', {})
    if filter_cfg.get('filter_low_variance'):
        mask, _ = pipeline_logic.filter_low_variance_genes(X_tr_sc, filter_cfg.get('variance_percentile', 30))
        X_tr_sc = X_tr_sc[:, mask]; X_te_sc = X_te_sc[:, mask]
        adata_train = adata_train[:, mask]; adata_test = adata_test[:, mask]; adata_all = adata_all[:, mask]

    x_train_tensor = torch.tensor(X_tr_sc, dtype=torch.float32).to(device)
    t_train_tensor = torch.tensor(adata_train.obs['age_numerical'].values, dtype=torch.float32).to(device)
    x_test_true = torch.tensor(X_te_sc, dtype=torch.float32).to(device)

    # 2. モデル初期化
    num_genes = x_train_tensor.shape[1]; hidden_dim = 64
    if version_name in ["v3", "v4"]: model_ae = models.TimeAwareAutoencoder(num_genes, hidden_dim)
    elif version_name in ["v1", "v2"]: model_ae = models.TimeAwareTransformer(num_genes, hidden_dim)
    else: model_ae = models.RobustCellAutoencoder(num_genes, hidden_dim)
    model_ae.to(device)
        
    # 3. AE訓練
    train_cfg = cfg.get('training', {})
    model_ae = pipeline_logic.train_autoencoder(
        model_ae, x_train_tensor, t_train_tensor,
        pretrain_epochs=train_cfg.get('ae_pretrain_epochs', 30),
        finetune_epochs=train_cfg.get('ae_finetune_epochs', 30),
        use_cov_loss=cfg.get('node', {}).get('use_covariance_loss', False)
    )
    
    # 4. OT軌道計算
    model_ae.eval()
    with torch.no_grad():
        is_tr = isinstance(model_ae, (models.TimeAwareAutoencoder, models.TimeAwareTransformer))
        if is_tr: z_tr = model_ae.encode(x_train_tensor.unsqueeze(0), t_train_tensor.unsqueeze(0).unsqueeze(-1)).squeeze(0)
        else: z_tr = model_ae.encode(x_train_tensor, t_train_tensor.unsqueeze(1))
    ot_trajs, t_bins = pipeline_logic.compute_ot_trajectories(z_tr, t_train_tensor, train_cfg.get('ot_num_bins', 30), cfg.get('ot'))
    
    # 5. NODE / SDE 訓練
    node_cfg = cfg.get('node', {}).copy()
    node_model = models.VectorFieldNet(hidden_dim).to(device)
    if str(node_cfg.get('model_type')).lower() == 'sde': node_cfg['diffusion_net'] = models.DiffusionNet(hidden_dim).to(device)
    node_model = pipeline_logic.train_latent_node(node_model, ot_trajs[0], t_bins, ot_trajs, node_cfg, train_cfg.get('node_train_epochs', 150))
    
    # 6. 推論
    t_cont = torch.linspace(t_bins.min(), t_bins.max(), steps=100).to(device)
    mc_samples = train_cfg.get('mc_samples', 30)
    pred_x_samples = []
    with torch.no_grad():
        for _ in tqdm(range(mc_samples), desc="Inference (MC Sampling)"):
            z0_s = ot_trajs[0] + ot_trajs[0].std(dim=0) * 0.1 * torch.randn_like(ot_trajs[0])
            pz = odeint(node_model, z0_s[0:1], t_cont, method='rk4').squeeze(1)
            pred_x_samples.append(model_ae.decode(pz).cpu().numpy())
    pred_x_mean = np.mean(pred_x_samples, axis=0)
        
    # 7. 定量評価 & 解析
    perf = pipeline_logic.evaluate_performance(pred_x_mean, x_test_true)
    target_markers = cfg.get('analysis', {}).get('target_markers', TARGET_MARKERS)
    
    # 全可視化
    res = pipeline_logic.run_kinematic_analysis(
        pred_x_mean, adata_train, cfg.get('clustering', {}), out_dir, target_markers, 
        pred_x_samples=pred_x_samples, t_cont=t_cont.cpu().numpy(),
        x_train=x_train_tensor, t_train=t_train_tensor
    )
    
    # SINDy
    sindy_metrics = pipeline_logic.run_sindy_analysis(res[5], res[4], t_cont.cpu().numpy(), adata_train, cfg.get('sindy', {}), out_dir)
    
    # テキスト出力: 遺伝子ランク情報と評価サマリー
    pipeline_logic.save_gene_rankings_and_summary(pred_x_mean, adata_train, out_dir, perf, target_markers)
    
    # メトリクスのマージ
    final_metrics = {**perf, "version": version_name, "final_status": "success"}
    if isinstance(sindy_metrics, dict) and "models" in sindy_metrics:
        for c, m in sindy_metrics["models"].items():
            final_metrics[f"sindy_cluster_{c}_r2"] = m.get("r2")
            final_metrics[f"sindy_cluster_{c}_bounded"] = m.get("forward_simulation_bounded")
    
    utils.write_metrics(out_dir, final_metrics)
    print(f"Pipeline complete for {version_name}. Metrics: {perf}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, default="v13")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()
    cfg = io.load_config(args.config, config.DEFAULT_CONFIG)
    out_dir = args.out_dir if args.out_dir else f"./results_{args.version}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_standard_pipeline(args.version, cfg, out_dir)
