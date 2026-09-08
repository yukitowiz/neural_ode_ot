import torch
from pipeline.core.models import RobustCellAutoencoder

model = RobustCellAutoencoder(input_dim=10)
x = torch.randn(5, 10)
t = torch.randn(5, 1)

try:
    z = model.encode(x, t)
    print("Success! Output shape:", z.shape)
except Exception as e:
    print("Error:", e)
