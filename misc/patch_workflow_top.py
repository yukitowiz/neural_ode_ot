with open("pipeline/workflow.py", "r") as f:
    content = f.read()

import re

# Add import scanpy as sc to the top
if "import scanpy as sc" not in content:
    content = content.replace("import os", "import os\nimport scanpy as sc")

# Replace the inline import and fix the saving logic
old_block = """                if getattr(self.cfg.data, "target_region", None) is not None and not getattr(self.cfg.stages, "train_models", True) and getattr(self.cfg.data, "global_model_regional_inference", False):
                    import scanpy as sc
                    h5ad_path = self.cfg.data.brain_integrated_h5ad if self.cfg.data.use_integrated_data else self.cfg.data.gtex_brain_h5ad
                    adata_full = sc.read_h5ad(h5ad_path, backed='r')
                    enc.fit(adata_full.obs[cond_cols])
                else:
                    enc.fit(adata_train.obs[cond_cols])"""

new_block = """                # Check if a pre-fitted encoder exists in the checkpoint directory
                load_dir = self.cfg.model_load_dir if getattr(self.cfg, "model_load_dir", None) else None
                enc_path = os.path.join(load_dir, "condition_encoder.pkl") if load_dir else None
                
                if not getattr(self.cfg.stages, "train_models", True) and enc_path and os.path.exists(enc_path):
                    with open(enc_path, "rb") as enc_file:
                        enc = pickle.load(enc_file)
                else:
                    # If we are doing regional zero-shot inference without a saved encoder, we MUST fit the encoder on the FULL dataset
                    # so the condition dimension matches the global model.
                    if getattr(self.cfg.data, "target_region", None) is not None and not getattr(self.cfg.stages, "train_models", True) and getattr(self.cfg.data, "global_model_regional_inference", False):
                        h5ad_path = self.cfg.data.brain_integrated_h5ad if self.cfg.data.use_integrated_data else self.cfg.data.gtex_brain_h5ad
                        adata_full = sc.read_h5ad(h5ad_path, backed='r')
                        enc.fit(adata_full.obs[cond_cols])
                    else:
                        enc.fit(adata_train.obs[cond_cols])
                    self.enc_to_save = enc"""

content = content.replace(old_block, new_block)

# Add saving of encoder to checkpoint
save_block_old = """        checkpoint_dir = os.path.join(out_dir, "checkpoints")
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        pred_x_file = os.path.join(checkpoint_dir, "pred_x_samples.pt")
        t_cont_file = os.path.join(checkpoint_dir, "t_continuous.pt")"""

save_block_new = """        checkpoint_dir = os.path.join(out_dir, "checkpoints")
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        pred_x_file = os.path.join(checkpoint_dir, "pred_x_samples.pt")
        t_cont_file = os.path.join(checkpoint_dir, "t_continuous.pt")
        
        # Save condition encoder if fitted
        if hasattr(self, "enc_to_save"):
            with open(os.path.join(checkpoint_dir, "condition_encoder.pkl"), "wb") as enc_file:
                pickle.dump(self.enc_to_save, enc_file)"""

content = content.replace(save_block_old, save_block_new)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
