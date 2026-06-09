from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MaskedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        self.register_buffer('mask', mask)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        masked_weight = self.weight * self.mask
        return F.linear(input, masked_weight, self.bias)

class BINNPredictor(nn.Module):
    """
    Biologically Informed Neural Network for downstream prediction.
    Typically Genes -> Pathways -> ... -> Output
    """
    def __init__(self, layers: list[MaskedLinear]):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.tanh(x)
        return x

def train_binn_model(
    model: BINNPredictor,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    lr: float = 1e-3,
    epochs: int = 100,
    batch_size: int = 32
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    
    dataset = torch.utils.data.TensorDataset(x_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            pred = model(batch_x)
            # Assuming regression for age prediction
            loss = F.mse_loss(pred.squeeze(), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    
    model.eval()
    return model
