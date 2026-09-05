with open("pipeline/core/models.py", "r") as f:
    content = f.read()

# Add ConditionedAutoencoder after RobustCellAutoencoder
cae_code = """
class ConditionedAutoencoder(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + condition_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, hidden_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + condition_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, input_dim)
        )

    def encode(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat([x, condition], dim=-1))

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, condition], dim=-1))
"""

content = content.replace(
    "class VariationalAutoencoder(nn.Module):",
    cae_code + "\nclass VariationalAutoencoder(nn.Module):"
)

# Add ConditionedVectorFieldNet and ConditionedODERunner after VectorFieldNet
cnode_code = """
class ConditionedVectorFieldNet(nn.Module):
    def __init__(self, latent_dim: int, condition_dim: int, hidden_dim: int = 64, dropout_p: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, t: torch.Tensor, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=torch.float32).to(z.device)
        # Handle shapes properly: condition needs to match z batch size
        # Condition comes in as [batch_size, condition_dim] usually.
        # But odeint can pass z of different shapes if not careful.
        if z.dim() == 3 and condition.dim() == 2:
            condition = condition.unsqueeze(1).expand(-1, z.size(1), -1)
        z_c = torch.cat([z, condition], dim=-1)
        return self.net(z_c)


class ConditionedODERunner(nn.Module):
    def __init__(self, ode_func, condition):
        super().__init__()
        self.ode_func = ode_func
        self.condition = condition

    def forward(self, t, z):
        return self.ode_func(t, z, self.condition)
"""

content = content.replace(
    "class DiffusionNet(nn.Module):",
    cnode_code + "\nclass DiffusionNet(nn.Module):"
)

with open("pipeline/core/models.py", "w") as f:
    f.write(content)
