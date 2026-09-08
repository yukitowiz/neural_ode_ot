import re

with open("pipeline/workflow.py", "r") as f:
    content = f.read()

# First, let's replace the `train_models` block entirely.
# I will write a function to dynamically replace the block starting at `if self.cfg.stages.train_models:`
# up to `# Save checkpoints`.

# Find the start index
start_str = "if self.cfg.stages.train_models:\n"
start_idx = content.find(start_str)

if start_idx != -1:
    end_str = "self.logger.info(f\"Checkpoints saved to {checkpoint_dir}\")\n        else:\n            self.logger.info(\"Skipping model training...\")\n"
    end_idx = content.find(end_str) + len(end_str)
    
    # We need to find the `checkpoint_data = None` block after `else:`
    end_skip_block_str = "checkpoint_data = None\n                t_continuous = None\n"
    end_skip_block_idx = content.find(end_skip_block_str, end_idx) + len(end_skip_block_str)
    
    new_block = """
        ae_model = None
        node_model = None
        z_train = None
        ot_trajs = None
        t_binned = None
        c_binned_0 = None
        
        # ------------------------------------------------------------------
        # Model Training / Loading
        # ------------------------------------------------------------------
        if self.cfg.stages.train_models:
            self.logger.info(f"Training autoencoder ({self.cfg.ae.model_type})")
            from pipeline.core.models import train_autoencoder, train_node
            ae_model, z_train = train_autoencoder(
                x_train, t_train, self.cfg.ae, self.cfg.device, conditions=conditions_train
            )
            self.logger.info(f"Autoencoder trained: z_train.shape={z_train.shape}")

            self.logger.info("Building OT trajectory")
            ot_trajs, t_binned, c_binned_0 = build_ot_trajectory_highres(
                z_train, t_train, c=conditions_train, num_bins=self.cfg.ot.num_bins,
                reg_start=self.cfg.ot.reg_start, reg_end=self.cfg.ot.reg_end,
                sinkhorn_eps=self.cfg.ot.sinkhorn_eps, unbalanced=self.cfg.ot.unbalanced,
                reg_m=self.cfg.ot.reg_m, normalize_cells=self.cfg.ot.normalize_cells, smooth=self.cfg.ot.smooth,
            )
            
            self.logger.info(f"Training {self.cfg.node.model_type.upper()}")
            node_model = train_node(
                ot_trajs, t_binned, self.cfg.node, self.cfg.device, conditions=c_binned_0
            )
            
            # Save model checkpoints
            if hasattr(ae_model, "state_dict"):
                torch.save(ae_model.state_dict(), os.path.join(checkpoint_dir, "ae_model.pt"))
            if hasattr(node_model, "state_dict"):
                torch.save(node_model.state_dict(), os.path.join(checkpoint_dir, "node_model.pt"))
        else:
            self.logger.info("Skipping model training, loading models...")
            from pipeline.core.models import TimeAwareTransformer, TimeAwareAutoencoder, VariationalAutoencoder, RobustCellAutoencoder
            from pipeline.core.models import ConditionedTimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedAutoencoder
            from pipeline.core.models import VectorFieldNet, ConditionedVectorFieldNet, ODERunner, ConditionedODERunner
            
            load_dir = self.cfg.model_load_dir if getattr(self.cfg, "model_load_dir", None) else checkpoint_dir
            
            # Reconstruct AE
            input_dim = x_train.shape[1]
            if getattr(self.cfg.ae, "use_condition", False) and conditions_train is not None:
                if self.cfg.ae.model_type == "transformer": ae_model = ConditionedTimeAwareTransformer(input_dim, conditions_train.shape[1], self.cfg.ae.hidden_dim)
                elif self.cfg.ae.model_type == "time_aware": ae_model = ConditionedTimeAwareAutoencoder(input_dim, conditions_train.shape[1], self.cfg.ae.hidden_dim)
                else: ae_model = ConditionedAutoencoder(input_dim, conditions_train.shape[1], self.cfg.ae.hidden_dim)
            else:
                if self.cfg.ae.model_type == "transformer": ae_model = TimeAwareTransformer(input_dim, self.cfg.ae.hidden_dim)
                elif self.cfg.ae.model_type == "time_aware": ae_model = TimeAwareAutoencoder(input_dim, self.cfg.ae.hidden_dim)
                elif self.cfg.ae.model_type == "vae": ae_model = VariationalAutoencoder(input_dim, self.cfg.ae.hidden_dim)
                else: ae_model = RobustCellAutoencoder(input_dim, self.cfg.ae.hidden_dim)
            
            ae_model.load_state_dict(torch.load(os.path.join(load_dir, "ae_model.pt"), map_location=self.cfg.device, weights_only=False))
            ae_model.to(self.cfg.device)
            ae_model.eval()
            
            # Reconstruct NODE
            latent_dim = self.cfg.ae.latent_dim if hasattr(self.cfg.ae, 'latent_dim') else self.cfg.ae.hidden_dim
            if getattr(self.cfg.node, "use_condition", False) and conditions_train is not None:
                node_vf = ConditionedVectorFieldNet(latent_dim, conditions_train.shape[1], self.cfg.node.hidden_dim, self.cfg.node.dropout_p)
                node_model = ConditionedODERunner(node_vf, conditions_train[0:1]) # Dummy condition, overridden later
            else:
                node_vf = VectorFieldNet(latent_dim, self.cfg.node.dropout_p)
                node_model = ODERunner(node_vf)
                
            node_model.load_state_dict(torch.load(os.path.join(load_dir, "node_model.pt"), map_location=self.cfg.device, weights_only=False))
            node_model.to(self.cfg.device)
            node_model.eval()
            
            # Also we need ot_trajs[0] and t_continuous for inference. 
            # If we didn't train, we need to rebuild the initial state (z0) from the current region's test set or train set.
            # To get accurate zero-shot inference for this region, we'll encode x_test to get z0.
            if getattr(self.cfg.stages, "run_inference", True):
                self.logger.info("Building initial state for inference from current dataset...")
                with torch.no_grad():
                    if getattr(self.cfg.ae, "use_condition", False) and conditions_test is not None:
                        z_test = ae_model.encode(x_test.to(self.cfg.device), conditions_test.to(self.cfg.device)).cpu()
                    else:
                        is_transformer = isinstance(ae_model, (TimeAwareAutoencoder, TimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedTimeAwareTransformer))
                        if is_transformer:
                            z_test = ae_model.encode(x_test.to(self.cfg.device), t_test.unsqueeze(0).unsqueeze(-1).to(self.cfg.device)).cpu()
                        else:
                            z_test = ae_model.encode(x_test.to(self.cfg.device)).cpu()
                
                # We use z_test as the starting point for this region's simulation. 
                # Specifically, we take the mean of the youngest cells to get a single z0, or just use the OT pipeline on z_test.
                # Simplest robust approach: build OT on the subset!
                ot_trajs, t_binned, c_binned_0 = build_ot_trajectory_highres(
                    z_test, t_test, c=conditions_test, num_bins=self.cfg.ot.num_bins,
                    reg_start=self.cfg.ot.reg_start, reg_end=self.cfg.ot.reg_end,
                    sinkhorn_eps=self.cfg.ot.sinkhorn_eps, unbalanced=self.cfg.ot.unbalanced,
                    reg_m=self.cfg.ot.reg_m, normalize_cells=self.cfg.ot.normalize_cells, smooth=self.cfg.ot.smooth,
                )

        # ------------------------------------------------------------------
        # Trajectory Inference
        # ------------------------------------------------------------------
        if getattr(self.cfg.stages, "run_inference", True):
            self.logger.info("Running NODE inference")
            t_continuous = torch.linspace(
                t_test.min().item() if 't_test' in locals() else t_train.min().item(),
                t_test.max().item() if 't_test' in locals() else t_train.max().item(),
                steps=self.cfg.node.inference_time_step,
            )
            
            # c_binned_0 comes from OT. 
            pred_z_samples = _sample_node_predictions(
                node_model,
                ot_trajs[0],
                t_continuous,
                n_samples=self.cfg.mc_samples,
                device=self.cfg.device,
                conditions=c_binned_0
            )

            self.logger.info("Decoding to expression space")
            ae_model.eval()
            with torch.no_grad():
                n_samp, T, n_cells, zdim = pred_z_samples.shape
                pred_x_list = []
                for s in range(n_samp):
                    z_tensor = pred_z_samples[s].to(self.cfg.device)
                    if getattr(self.cfg.ae, "use_condition", False) and c_binned_0 is not None:
                        T_steps = z_tensor.shape[0]
                        c_expanded = c_binned_0.unsqueeze(0).expand(T_steps, -1, -1).to(self.cfg.device)
                        decoded = ae_model.decode(z_tensor, c_expanded).cpu()
                    else:
                        decoded = ae_model.decode(z_tensor).cpu()
                    pred_x_list.append(decoded.unsqueeze(0))
                pred_x_samples = torch.cat(pred_x_list, dim=0)

            checkpoint_data = {
                "mean_pred_x": pred_x_samples.mean(dim=(0, 2)).cpu(),
                "std_pred_x": pred_x_samples.std(dim=(0, 2)).cpu(),
                "pred_x_node": pred_x_samples.mean(dim=0).cpu(),
                "pred_x_samples_viz": torch.stack([pred_x_samples[i].mean(dim=1).cpu() for i in range(pred_x_samples.shape[0])]),
                "num_genes": pred_x_samples.size(-1),
                "mc_samples": self.cfg.mc_samples
            }
            del pred_x_samples
            
            torch.save(checkpoint_data, pred_x_file)
            torch.save(t_continuous, t_cont_file)
            self.logger.info(f"Predictions saved to {checkpoint_dir}")
        else:
            self.logger.info("Skipping inference, loading pred_x_samples.pt...")
            if os.path.exists(pred_x_file) and os.path.exists(t_cont_file):
                checkpoint_data = torch.load(pred_x_file, map_location="cpu", weights_only=False)
                t_continuous = torch.load(t_cont_file, map_location="cpu", weights_only=False)
                # Legacy check
                if not isinstance(checkpoint_data, dict):
                    pred_x_samples = checkpoint_data
                    checkpoint_data = {
                        "mean_pred_x": pred_x_samples.mean(dim=(0, 2)).cpu(),
                        "std_pred_x": pred_x_samples.std(dim=(0, 2)).cpu(),
                        "pred_x_node": pred_x_samples.mean(dim=0).cpu(),
                        "pred_x_samples_viz": torch.stack([pred_x_samples[i].mean(dim=1).cpu() for i in range(pred_x_samples.shape[0])]),
                        "num_genes": pred_x_samples.size(-1),
                        "mc_samples": pred_x_samples.shape[0]
                    }
            else:
                self.logger.warning(f"Checkpoints not found in {checkpoint_dir}. Setting predictions to None.")
                checkpoint_data = None
                t_continuous = None
"""
    
    content = content[:start_idx] + new_block + content[end_skip_block_idx:]

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
