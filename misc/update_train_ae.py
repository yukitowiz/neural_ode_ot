with open("pipeline/core/models.py", "r") as f:
    lines = f.readlines()

new_lines = []
in_train_ae = False
for i, line in enumerate(lines):
    if line.startswith("def train_autoencoder"):
        in_train_ae = True
    if in_train_ae and "if cfg.use_condition and conditions is not None:" in line:
        # replace the instantiation block
        block = """    if cfg.use_condition and conditions is not None:
        if cfg.model_type == "transformer": model = ConditionedTimeAwareTransformer(input_dim, conditions.shape[1], cfg.hidden_dim)
        elif cfg.model_type == "time_aware": model = ConditionedTimeAwareAutoencoder(input_dim, conditions.shape[1], cfg.hidden_dim)
        else: model = ConditionedAutoencoder(input_dim, conditions.shape[1], cfg.hidden_dim)
    else:
        if cfg.model_type == "transformer": model = TimeAwareTransformer(input_dim, cfg.hidden_dim)
        elif cfg.model_type == "time_aware": model = TimeAwareAutoencoder(input_dim, cfg.hidden_dim)
        elif cfg.model_type == "vae": model = VariationalAutoencoder(input_dim, cfg.hidden_dim)
        else: model = RobustCellAutoencoder(input_dim, cfg.hidden_dim)
"""
        new_lines.append(block)
        # skip the next 6 lines
        continue
    if in_train_ae and "else:" in line and "model =" in lines[i-1] and "cfg.model_type" in lines[i-1]:
        continue # skipped by above logic
    if in_train_ae and "elif cfg.model_type ==" in line:
        continue
    if in_train_ae and "else: model =" in line and "RobustCellAutoencoder" in line:
        continue
    if in_train_ae and "if cfg.model_type == \"transformer\":" in line:
        continue
    
    # Also update is_transformer check
    if in_train_ae and "is_transformer = isinstance(model, (TimeAwareAutoencoder, TimeAwareTransformer))" in line:
        new_lines.append("    is_transformer = isinstance(model, (TimeAwareAutoencoder, TimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedTimeAwareTransformer))\n")
        continue

    # Update pretraining encode calls
    if in_train_ae and "if cfg.use_condition and conditions is not None: z = model.encode(xa, conditions.to(device))" in line:
        new_lines.append("            if cfg.use_condition and conditions is not None:\n")
        new_lines.append("                if is_transformer: z = model.encode(xa, ta, conditions.to(device))\n")
        new_lines.append("                else: z = model.encode(xa, conditions.to(device))\n")
        continue
    if in_train_ae and "else: z = model.encode(xa, ta)" in line:
        new_lines.append("            else: z = model.encode(xa, ta)\n")
        continue

    # Update finetuning encode calls
    if in_train_ae and "if cfg.use_condition and conditions is not None: z = model.encode(xt, conditions.to(device))" in line:
        new_lines.append("        if cfg.use_condition and conditions is not None:\n")
        new_lines.append("            if is_transformer: z = model.encode(xt, tt, conditions.to(device))\n")
        new_lines.append("            else: z = model.encode(xt, conditions.to(device))\n")
        continue
    if in_train_ae and "else: z = model.encode(xt, tt)" in line:
        new_lines.append("        else: z = model.encode(xt, tt)\n")
        continue

    new_lines.append(line)

with open("pipeline/core/models.py", "w") as f:
    f.writelines(new_lines)

