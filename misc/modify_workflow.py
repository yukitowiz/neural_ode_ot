import re

with open("pipeline/workflow.py", "r") as f:
    code = f.read()

# 1. Modify the training block
train_block_pattern = r"(# ------------------------------------------------------------------\n\s+# 2\. Autoencoder[\s\S]*?self\.logger\.info\(f\"x_gene_features: \{x_gene_features\.shape\}\"\))"

train_replacement = """        checkpoint_dir = os.path.join(out_dir, "checkpoints")
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        pred_x_file = os.path.join(checkpoint_dir, "pred_x_samples.pt")
        t_cont_file = os.path.join(checkpoint_dir, "t_continuous.pt")

        if self.cfg.stages.train_models:
            # ------------------------------------------------------------------
            # 2. Autoencoder
            # ------------------------------------------------------------------
            self.logger.info(f"Training autoencoder ({self.cfg.ae.model_type})")
            ae_model, z_train = train_autoencoder(
                x_train, t_train, self.cfg.ae, self.cfg.device, conditions=conditions_train
            )
            self.logger.info(f"Autoencoder trained: z_train.shape={z_train.shape}")

            # ------------------------------------------------------------------
            # 3. OT trajectory
            # ------------------------------------------------------------------
            self.logger.info("Building OT trajectory")
            ot_trajs, t_binned, c_binned_0 = build_ot_trajectory_highres(
                z_train,
                t_train,
                c=conditions_train,
                num_bins=self.cfg.ot.num_bins,
                reg_start=self.cfg.ot.reg_start,
                reg_end=self.cfg.ot.reg_end,
                sinkhorn_eps=self.cfg.ot.sinkhorn_eps,
                unbalanced=self.cfg.ot.unbalanced,
                reg_m=self.cfg.ot.reg_m,
                normalize_cells=self.cfg.ot.normalize_cells,
                smooth=self.cfg.ot.smooth,
            )
            self.logger.info(f"OT trajectory shape: {ot_trajs.shape}")

            # ------------------------------------------------------------------
            # 4. Neural ODE / SDE
            # ------------------------------------------------------------------
            self.logger.info(f"Training {self.cfg.node.model_type.upper()}")
            node_model = train_node(
                ot_trajs[0], t_binned, ot_trajs, self.cfg.node, self.cfg.device, c_binned_0
            )

            # ------------------------------------------------------------------
            # 5. MC-Dropout inference -> expression space
            # ------------------------------------------------------------------
            self.logger.info(
                f"Running MC-Dropout inference (self.cfg.mc_samples={self.cfg.mc_samples})"
            )
            t_continuous = torch.linspace(
                t_train.min().item(),
                t_train.max().item(),
                steps=self.cfg.node.inference_time_step,
            )
            pred_z_samples = _sample_node_predictions(
                node_model,
                ot_trajs[0],
                t_continuous,
                n_samples=self.cfg.mc_samples,
                device=self.cfg.device,
                conditions=c_binned_0
            )
            self.logger.info(f"pred_z_samples.shape={pred_z_samples.shape}")

            self.logger.info("Decoding to expression space")
            ae_model.eval()
            with torch.no_grad():
                n_samp, T, n_cells, zdim = pred_z_samples.shape
                pred_x_list = []
                for s in range(n_samp):
                    z_tensor = pred_z_samples[s].to(self.cfg.device)
                    if self.cfg.ae.use_condition and c_binned_0 is not None:
                        T_steps = z_tensor.shape[0]
                        c_expanded = c_binned_0.unsqueeze(0).expand(T_steps, -1, -1).to(self.cfg.device)
                        decoded = ae_model.decode(z_tensor, c_expanded).cpu()
                    else:
                        decoded = ae_model.decode(z_tensor).cpu()
                    pred_x_list.append(decoded.unsqueeze(0))
                pred_x_samples = torch.cat(
                    pred_x_list, dim=0
                )  # [n_samples, T, cells, genes]

            # Save checkpoints
            torch.save(pred_x_samples, pred_x_file)
            torch.save(t_continuous, t_cont_file)
            if hasattr(ae_model, "state_dict"):
                torch.save(ae_model.state_dict(), os.path.join(checkpoint_dir, "ae_model.pt"))
            if hasattr(node_model, "state_dict"):
                torch.save(node_model.state_dict(), os.path.join(checkpoint_dir, "node_model.pt"))
            self.logger.info(f"Checkpoints saved to {checkpoint_dir}")
        else:
            self.logger.info("Skipping model training, loading checkpoints...")
            if not os.path.exists(pred_x_file) or not os.path.exists(t_cont_file):
                raise FileNotFoundError(f"Checkpoints not found in {checkpoint_dir}. Cannot skip training.")
            pred_x_samples = torch.load(pred_x_file)
            t_continuous = torch.load(t_cont_file)
            pred_z_samples = None # Will not be available if skipping

        mean_pred_x = pred_x_samples.mean(dim=(0, 2)).numpy()  # [T, genes]
        std_pred_x = pred_x_samples.std(dim=(0, 2)).numpy() / np.sqrt(
            self.cfg.mc_samples
        )  # [T, genes], Standard Error of the Mean: SEM
        pred_x_node = pred_x_samples.mean(dim=0).numpy()  # [T, cells, genes]
        num_genes = pred_x_samples.size(-1)
        x_gene_features = einops.rearrange(
            pred_x_node, "t c g -> g (t c)"
        )  # [T, cells, genes] -> [genes, T, cells] -> [genes, T * cells]
        self.logger.info(f"x_gene_features: {x_gene_features.shape}")"""

if not re.search(r"checkpoint_dir", code):
    code = re.sub(train_block_pattern, train_replacement, code)

# Helper function to wrap blocks properly
def wrap_block(code, section_title, stage_flag, next_section_title=None):
    if next_section_title:
        pattern = rf"(        # ------------------------------------------------------------------\n\s+# {section_title}[\s\S]*?)(?=\n        # ------------------------------------------------------------------\n\s+# {next_section_title})"
    else:
        pattern = rf"(        # ------------------------------------------------------------------\n\s+# {section_title}[\s\S]*?)(?=\Z|    def )"
        
    def repl(m):
        block = m.group(1)
        lines = block.split('\n')
        if any(f"if self.cfg.stages.{stage_flag}:" in line for line in lines):
            return block
        
        header = lines[:3]
        body = lines[3:]
        
        wrapped_body = [f"        if self.cfg.stages.{stage_flag}:"]
        for line in body:
            if line.strip() == "":
                wrapped_body.append("")
            elif line.startswith("        "):
                wrapped_body.append("    " + line)
            elif line.startswith("    "):
                # If there are any stray lines, indent them accordingly
                wrapped_body.append("    " + line)
            else:
                wrapped_body.append("    " + line)
                
        return '\n'.join(header + wrapped_body)
    
    return re.sub(pattern, repl, code)

code = wrap_block(code, r"6\. Metrics", "evaluate_metrics", r"7\. Kinematic Clustering & Markers")
code = wrap_block(code, r"7\. Kinematic Clustering & Markers", "clustering", r"8\. SINDy Analysis \(Non-linear dynamics\)")
code = wrap_block(code, r"8\. SINDy Analysis \(Non-linear dynamics\)", "sindy", r"9\. GRN Inference")
code = wrap_block(code, r"9\. GRN Inference", "grn", r"10\. Causal Network \(Granger\)")
code = wrap_block(code, r"10\. Causal Network \(Granger\)", "causal", r"11\. Trajectory Validations & Visualizations")
code = wrap_block(code, r"11\. Trajectory Validations & Visualizations", "visualization")

with open("pipeline/workflow.py", "w") as f:
    f.write(code)

print("Modification complete.")
