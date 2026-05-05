import torch
import torch.nn.functional as F
import numpy as np

def original_compute_covariance_loss(pred_z, target_z):
    pred_flat = pred_z.reshape(-1, pred_z.shape[-1])
    target_flat = target_z.reshape(-1, target_z.shape[-1])
    pred_centered = pred_flat - pred_flat.mean(dim=0, keepdim=True)
    target_centered = target_flat - target_flat.mean(dim=0, keepdim=True)
    n = max(pred_centered.shape[0] - 1, 1)
    pred_cov = (pred_centered.t() @ pred_centered) / n
    target_cov = (target_centered.t() @ target_centered) / n
    return F.mse_loss(pred_cov, target_cov)

def optimized_compute_covariance_loss(pred_z, target_z):
    pred_flat = pred_z.reshape(-1, pred_z.shape[-1])
    target_flat = target_z.reshape(-1, target_z.shape[-1])
    N, D = pred_flat.shape
    pred_centered = pred_flat - pred_flat.mean(dim=0, keepdim=True)
    target_centered = target_flat - target_flat.mean(dim=0, keepdim=True)
    n_minus_1 = max(N - 1, 1)
    if D > N:
        AA_t = pred_centered @ pred_centered.t()
        BB_t = target_centered @ target_centered.t()
        AB_t = pred_centered @ target_centered.t()
        term1 = torch.sum(AA_t.double() * AA_t.double())
        term2 = torch.sum(BB_t.double() * BB_t.double())
        term3 = torch.sum(AB_t.double() * AB_t.double())
        fro_sq = (term1 + term2 - 2 * term3) / (n_minus_1 ** 2)
        return (torch.clamp(fro_sq, min=0.0) / (D ** 2)).to(pred_z.dtype)
    else:
        pred_cov = (pred_centered.t() @ pred_centered) / n_minus_1
        target_cov = (target_centered.t() @ target_centered) / n_minus_1
        return F.mse_loss(pred_cov, target_cov)

def test_equivalence():
    print("Testing equivalence for small D...")
    N, D = 100, 200
    pred_z = torch.randn(N, D)
    target_z = torch.randn(N, D)
    
    # D > N will trigger optimized path in my test (if I set it so)
    # Actually I set D=200, N=100. So D > N.
    loss_orig = original_compute_covariance_loss(pred_z, target_z)
    loss_opt = optimized_compute_covariance_loss(pred_z, target_z)
    
    print(f"Original Loss: {loss_orig.item():.8f}")
    print(f"Optimized Loss: {loss_opt.item():.8f}")
    diff = abs(loss_orig.item() - loss_opt.item())
    print(f"Difference: {diff:.8e}")
    assert diff < 1e-7, "Losses are not equivalent!"
    print("Equivalence test passed!")

def test_large_d_no_oom():
    print("\nTesting large D (should not OOM)...")
    # Simulation of 56000 genes, 500 samples
    N, D = 500, 56000
    # Use CPU to avoid OOM if GPU is small, but the point is memory efficiency.
    # On CPU, 56000x56000 float32 would take 12.5GB.
    # My machine might have enough RAM, but the original would be slow/heavy.
    # The optimized path only uses 500x500 matrices (1MB).
    
    pred_z = torch.randn(N, D)
    target_z = torch.randn(N, D)
    
    try:
        loss_opt = optimized_compute_covariance_loss(pred_z, target_z)
        print(f"Optimized Loss (Large D): {loss_opt.item():.8f}")
        print("Large D test passed without OOM!")
    except RuntimeError as e:
        print(f"OOM or Error occurred: {e}")
        raise

if __name__ == "__main__":
    test_equivalence()
    test_large_d_no_oom()
