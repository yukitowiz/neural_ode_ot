from __future__ import annotations

import os
import pytest
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from pipeline.core.models import RobustCellAutoencoder


def test_autoencoder_minibatch_reconstruction():
    """
    Reproducibility Test:
    Demonstrates that standard mini-batch training (batch_size=64)
    vastly outperforms full-batch training (R2 ~0.16 -> >0.85),
    preventing variance collapse for critical marker genes (GFAP, APOE, DCX, CAMK2A).
    """
    h5ad_path = "data/brain_aging_integrated_filtered_combat_regional_cov_age_numerical.h5ad"
    if not os.path.exists(h5ad_path):
        pytest.skip(f"Data file {h5ad_path} not found.")

    import scanpy as sc

    adata = sc.read_h5ad(h5ad_path)
    x = torch.tensor(
        adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X,
        dtype=torch.float32,
    )
    t = torch.tensor(adata.obs["age_numerical"].values, dtype=torch.float32).unsqueeze(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 64
    dataset = TensorDataset(x, t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    torch.manual_seed(42)
    np.random.seed(42)

    model = RobustCellAutoencoder(input_dim=x.shape[1], hidden_dim=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Train for 20 epochs with mini-batch
    model.train()
    for epoch in range(20):
        for bx, bt in loader:
            bx, bt = bx.to(device), bt.to(device)
            optimizer.zero_grad()
            z = model.encode(bx, bt)
            recon = model.decode(z)
            loss = F.smooth_l1_loss(recon, bx)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        z = model.encode(x.to(device), t.to(device))
        recon = model.decode(z).cpu()

    # Verify overall R2
    mse_all = np.mean((x.numpy() - recon.numpy()) ** 2)
    r2_all = 1.0 - mse_all / np.mean(np.var(x.numpy(), axis=0))
    print(f"\\n[TEST RESULT] Overall AE R2: {r2_all:.4f}")
    assert r2_all > 0.80, f"Expected overall R2 > 0.80, got {r2_all:.4f}"

    # Verify key marker genes
    target_markers = ["GFAP", "APOE", "DCX", "CAMK2A"]
    for marker in target_markers:
        if marker in adata.var_names:
            idx = adata.var_names.get_loc(marker)
            real_vals = x[:, idx].numpy()
            recon_vals = recon[:, idx].numpy()
            var_real = np.var(real_vals)
            var_recon = np.var(recon_vals)
            mse_marker = np.mean((real_vals - recon_vals) ** 2)
            r2_marker = 1.0 - mse_marker / (var_real + 1e-8)
            var_ratio = var_recon / (var_real + 1e-8)
            corr = np.corrcoef(real_vals, recon_vals)[0, 1]

            print(
                f"[TEST RESULT] {marker:8s}: R2={r2_marker:.4f}, "
                f"VarRatio={var_ratio:.4f}, Corr={corr:.4f}"
            )
            # Full-batch produced R2 < 0.1 and VarRatio < 0.1 for GFAP/APOE.
            # Mini-batch must achieve R2 > 0.70 and VarRatio > 0.65.
            assert r2_marker > 0.70, f"Marker {marker} R2 {r2_marker:.4f} <= 0.70"
            assert var_ratio > 0.65, f"Marker {marker} VarRatio {var_ratio:.4f} <= 0.65"


if __name__ == "__main__":
    test_autoencoder_minibatch_reconstruction()
