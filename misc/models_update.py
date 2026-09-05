with open('pipeline/core/models.py', 'r') as f:
    content = f.read()

cond_time_aware_ae = """
class ConditionedTimeAwareAutoencoder(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder_linear = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim + condition_dim, input_dim)

    def encode(self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.encoder_linear(torch.cat([x, condition], dim=-1)) + self.time_embed(t))

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, condition], dim=-1))
"""

cond_time_aware_transformer = """
class ConditionedTimeAwareTransformer(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim + condition_dim, input_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        out = self.transformer(self.encoder(torch.cat([x, condition], dim=-1)) + self.time_embed(t))
        return self.decoder(torch.cat([out, condition], dim=-1))

    def encode(self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.encoder(torch.cat([x, condition], dim=-1)) + self.time_embed(t))

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, condition], dim=-1))
"""

# Insert these classes after TimeAwareTransformer
idx = content.find("class VectorFieldNet(nn.Module):")
if idx != -1:
    content = content[:idx] + cond_time_aware_ae + "\n" + cond_time_aware_transformer + "\n\n" + content[idx:]
    with open('pipeline/core/models.py', 'w') as f:
        f.write(content)
    print("Classes added successfully")
else:
    print("VectorFieldNet class not found.")
