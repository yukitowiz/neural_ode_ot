with open("pipeline/core/models.py", "r") as f:
    content = f.read()

# Replace train_autoencoder
old_ae_def = "def train_autoencoder(x_train: torch.Tensor, t_train: torch.Tensor, cfg: AutoencoderConfig, device: str = \"cpu\", x_all: torch.Tensor | None = None, t_all: torch.Tensor | None = None):"
new_ae_def = "def train_autoencoder(x_train: torch.Tensor, t_train: torch.Tensor, cfg: AutoencoderConfig, device: str = \"cpu\", x_all: torch.Tensor | None = None, t_all: torch.Tensor | None = None, conditions: torch.Tensor | None = None):"
content = content.replace(old_ae_def, new_ae_def)

# Update the instantiation in train_autoencoder
old_inst = """    input_dim = x_train.shape[1]
    if cfg.model_type == "transformer": model = TimeAwareTransformer(input_dim, cfg.hidden_dim)
    elif cfg.model_type == "time_aware": model = TimeAwareAutoencoder(input_dim, cfg.hidden_dim)
    elif cfg.model_type == "vae": model = VariationalAutoencoder(input_dim, cfg.hidden_dim)
    else: model = RobustCellAutoencoder(input_dim, cfg.hidden_dim)"""

new_inst = """    input_dim = x_train.shape[1]
    if cfg.use_condition and conditions is not None:
        model = ConditionedAutoencoder(input_dim, conditions.shape[1], cfg.hidden_dim)
    else:
        if cfg.model_type == "transformer": model = TimeAwareTransformer(input_dim, cfg.hidden_dim)
        elif cfg.model_type == "time_aware": model = TimeAwareAutoencoder(input_dim, cfg.hidden_dim)
        elif cfg.model_type == "vae": model = VariationalAutoencoder(input_dim, cfg.hidden_dim)
        else: model = RobustCellAutoencoder(input_dim, cfg.hidden_dim)"""
content = content.replace(old_inst, new_inst)

# Replace the forward passes
old_encode1 = "            z = model.encode(xa, ta)"
new_encode1 = """            if cfg.use_condition and conditions is not None: z = model.encode(xa, conditions.to(device))
            else: z = model.encode(xa, ta)"""
content = content.replace(old_encode1, new_encode1)

old_decode1 = "            recon = model.decode(z)"
new_decode1 = """            if cfg.use_condition and conditions is not None: recon = model.decode(z, conditions.to(device))
            else: recon = model.decode(z)"""
content = content.replace(old_decode1, new_decode1)

old_encode2 = "        z = model.encode(xt, tt)"
new_encode2 = """        if cfg.use_condition and conditions is not None: z = model.encode(xt, conditions.to(device))
        else: z = model.encode(xt, tt)"""
content = content.replace(old_encode2, new_encode2)

old_decode2 = "        recon = model.decode(z)"
new_decode2 = """        if cfg.use_condition and conditions is not None: recon = model.decode(z, conditions.to(device))
        else: recon = model.decode(z)"""
content = content.replace(old_decode2, new_decode2)

old_encode3 = "        z_train = model.encode(xt, tt).reshape(-1, cfg.hidden_dim).cpu()"
new_encode3 = """        if cfg.use_condition and conditions is not None:
            z_train = model.encode(xt, conditions.to(device)).reshape(-1, cfg.hidden_dim).cpu()
        else:
            z_train = model.encode(xt, tt).reshape(-1, cfg.hidden_dim).cpu()"""
content = content.replace(old_encode3, new_encode3)


# Replace train_node
old_node_def = "def train_node(z0: torch.Tensor, t_obs: torch.Tensor, ot_trajs: torch.Tensor, cfg: NodeConfig, device: str = \"cpu\"):"
new_node_def = "def train_node(z0: torch.Tensor, t_obs: torch.Tensor, ot_trajs: torch.Tensor, cfg: NodeConfig, device: str = \"cpu\", conditions: torch.Tensor | None = None):"
content = content.replace(old_node_def, new_node_def)

old_node_inst = """    if cfg.model_type == "phoenix":
        node_vf = PHOENIX_ODEFunc(num_genes=z0.shape[1], hill_n=cfg.hill_n, hill_k=cfg.hill_k).to(device)
    else:
        node_vf = VectorFieldNet(dim=z0.shape[1], dropout_p=cfg.dropout_p).to(device)"""
new_node_inst = """    if cfg.use_condition and conditions is not None:
        node_vf = ConditionedVectorFieldNet(latent_dim=z0.shape[1], condition_dim=conditions.shape[1], dropout_p=cfg.dropout_p).to(device)
    elif cfg.model_type == "phoenix":
        node_vf = PHOENIX_ODEFunc(num_genes=z0.shape[1], hill_n=cfg.hill_n, hill_k=cfg.hill_k).to(device)
    else:
        node_vf = VectorFieldNet(dim=z0.shape[1], dropout_p=cfg.dropout_p).to(device)"""
content = content.replace(old_node_inst, new_node_inst)

old_node_fwd = "        pred_z = odeint(node_vf, z0.to(device), t_obs.to(device), method=cfg.method)"
new_node_fwd = """        if cfg.use_condition and conditions is not None:
            runner = ConditionedODERunner(node_vf, conditions.to(device))
            pred_z = odeint(runner, z0.to(device), t_obs.to(device), method=cfg.method)
        else:
            pred_z = odeint(node_vf, z0.to(device), t_obs.to(device), method=cfg.method)"""
content = content.replace(old_node_fwd, new_node_fwd)

with open("pipeline/core/models.py", "w") as f:
    f.write(content)

