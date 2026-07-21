import torch
from pipeline.core.models import ConditionedAutoencoder, ConditionedVectorFieldNet, ConditionedODERunner
from torchdiffeq import odeint

def test_conditioned_autoencoder():
    batch_size = 10
    input_dim = 20
    condition_dim = 3
    hidden_dim = 16
    
    x = torch.randn(batch_size, input_dim)
    c = torch.randn(batch_size, condition_dim)
    
    model = ConditionedAutoencoder(input_dim, condition_dim, hidden_dim)
    
    z = model.encode(x, c)
    assert z.shape == (batch_size, hidden_dim)
    
    recon = model.decode(z, c)
    assert recon.shape == (batch_size, input_dim)

def test_conditioned_vector_field():
    batch_size = 10
    latent_dim = 16
    condition_dim = 3
    
    z = torch.randn(batch_size, latent_dim)
    c = torch.randn(batch_size, condition_dim)
    t = torch.tensor(0.0)
    
    model = ConditionedVectorFieldNet(latent_dim, condition_dim)
    
    dz = model(t, z, c)
    assert dz.shape == (batch_size, latent_dim)

def test_conditioned_ode_runner():
    batch_size = 10
    latent_dim = 16
    condition_dim = 3
    t_steps = torch.linspace(0, 1, 5)
    
    z0 = torch.randn(batch_size, latent_dim)
    c = torch.randn(batch_size, condition_dim)
    
    model = ConditionedVectorFieldNet(latent_dim, condition_dim)
    runner = ConditionedODERunner(model, c)
    
    out = odeint(runner, z0, t_steps, method="euler")
    assert out.shape == (5, batch_size, latent_dim)
