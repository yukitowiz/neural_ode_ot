with open("pipeline/workflow.py", "r") as f:
    content = f.read()

import re

old_block = """            # Also we need ot_trajs[0] and t_continuous for inference. 
            # If we didn't train, we need to rebuild the initial state (z0) from the current region's test set or train set.
            # To get accurate zero-shot inference for this region, we'll encode x_test to get z0.
            if getattr(self.cfg.stages, "run_inference", True):
                self.logger.info("Building initial state for inference from current dataset...")
                with torch.no_grad():
                    from pipeline.core.models import VariationalAutoencoder, TimeAwareAutoencoder, TimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedTimeAwareTransformer
                    is_vae = isinstance(ae_model, VariationalAutoencoder)
                    is_transformer = isinstance(ae_model, (TimeAwareAutoencoder, TimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedTimeAwareTransformer))
                    xt = x_test.to(self.cfg.device)
                    tt = t_test.unsqueeze(-1).to(self.cfg.device) if not is_transformer else t_test.unsqueeze(0).unsqueeze(-1).to(self.cfg.device)
                    
                    if is_vae:
                        mu, _ = ae_model.encode(xt)
                        z_test = mu.cpu()
                    elif getattr(self.cfg.ae, "use_condition", False) and conditions_test is not None:
                        c = conditions_test.to(self.cfg.device)
                        if is_transformer:
                            z_test = ae_model.encode(xt, tt, c).cpu()
                        else:
                            z_test = ae_model.encode(xt, c).cpu()
                    else:
                        z_test = ae_model.encode(xt, tt).cpu()
                
                # We use z_test as the starting point for this region's simulation. 
                # Specifically, we take the mean of the youngest cells to get a single z0, or just use the OT pipeline on z_test.
                # Simplest robust approach: build OT on the subset!
                ot_trajs, t_binned, c_binned_0 = build_ot_trajectory_highres(
                    z_test, t_test, c=conditions_test, num_bins=self.cfg.ot.num_bins,"""

new_block = """            # Also we need ot_trajs[0] and t_continuous for inference. 
            # If we didn't train, we need to rebuild the initial state (z0) from the current region's train set.
            # To get accurate zero-shot inference for this region across the full lifespan, we encode x_train to get z_train.
            if getattr(self.cfg.stages, "run_inference", True):
                self.logger.info("Building initial state for inference from current dataset...")
                with torch.no_grad():
                    from pipeline.core.models import VariationalAutoencoder, TimeAwareAutoencoder, TimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedTimeAwareTransformer
                    is_vae = isinstance(ae_model, VariationalAutoencoder)
                    is_transformer = isinstance(ae_model, (TimeAwareAutoencoder, TimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedTimeAwareTransformer))
                    xt = x_train.to(self.cfg.device)
                    tt = t_train.unsqueeze(-1).to(self.cfg.device) if not is_transformer else t_train.unsqueeze(0).unsqueeze(-1).to(self.cfg.device)
                    
                    if is_vae:
                        mu, _ = ae_model.encode(xt)
                        z_train = mu.cpu()
                    elif getattr(self.cfg.ae, "use_condition", False) and conditions_train is not None:
                        c = conditions_train.to(self.cfg.device)
                        if is_transformer:
                            z_train = ae_model.encode(xt, tt, c).cpu()
                        else:
                            z_train = ae_model.encode(xt, c).cpu()
                    else:
                        z_train = ae_model.encode(xt, tt).cpu()
                
                # We use z_train as the starting point for this region's simulation to cover the full lifespan.
                # Specifically, we take the mean of the youngest cells to get a single z0, or just use the OT pipeline on z_train.
                # Simplest robust approach: build OT on the full subset!
                ot_trajs, t_binned, c_binned_0 = build_ot_trajectory_highres(
                    z_train, t_train, c=conditions_train, num_bins=self.cfg.ot.num_bins,"""

content = content.replace(old_block, new_block)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
