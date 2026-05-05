import torch
import torch.nn as nn
import torch.nn.functional as F

class RobustCellAutoencoder(nn.Module):
    """v5-v13で使用される標準的なAE"""
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + 1, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, hidden_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, input_dim)
        )

    def encode(self, x, t):
        return self.encoder(torch.cat([x, t], dim=-1))

    def decode(self, z):
        return self.decoder(z)

class TimeAwareAutoencoder(nn.Module):
    """v3, v4で使用されるTransformerベースのAE"""
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.encoder_linear = nn.Linear(input_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def encode(self, x, t):
        return self.transformer(self.encoder_linear(x) + self.time_embed(t))

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, t):
        return self.decode(self.encode(x, t))

class TimeAwareTransformer(nn.Module):
    """v1, v2で使用される初期のTransformer"""
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, t):
        out = self.transformer(self.encoder(x) + self.time_embed(t))
        return self.decoder(out)

class VectorFieldNet(nn.Module):
    """Neural ODEのドリフト関数"""
    def __init__(self, dim, dropout_p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Dropout(p=dropout_p),
            nn.Linear(64, dim)
        )

    def forward(self, t, z):
        return self.net(z)

class DiffusionNet(nn.Module):
    """SDEの拡散関数 (v11-v13)"""
    def __init__(self, dim, dropout_p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Dropout(p=dropout_p),
            nn.Linear(64, dim),
            nn.Softplus()
        )

    def forward(self, t_or_z, z=None):
        if z is None:
            z = t_or_z
        return self.net(z)

class VariationalAutoencoder(nn.Module):
    """Phase 3 (v12-v13) で導入されたVAE"""
    def __init__(self, input_dim, hidden_dim=64, latent_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)
        self.latent_dim = latent_dim

    def encode(self, x):
        h = torch.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = torch.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z
