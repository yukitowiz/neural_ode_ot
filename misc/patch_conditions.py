with open("pipeline/workflow.py", "r") as f:
    content = f.read()

import re
old_block = """        if (getattr(self.cfg.ae, "use_condition", False) or getattr(self.cfg.node, "use_condition", False)) and getattr(self.cfg.node, "condition_columns", None):
            cond_cols = list(self.cfg.node.condition_columns)
            if all(col in adata_train.obs.columns for col in cond_cols):
                enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                train_cond_df = adata_train.obs[cond_cols]
                test_cond_df = adata_test.obs[cond_cols]
                conditions_train = torch.tensor(enc.fit_transform(train_cond_df), dtype=torch.float32)
                conditions_test = torch.tensor(enc.transform(test_cond_df), dtype=torch.float32)"""

new_block = """        if (getattr(self.cfg.ae, "use_condition", False) or getattr(self.cfg.node, "use_condition", False)) and getattr(self.cfg.node, "condition_columns", None):
            cond_cols = list(self.cfg.node.condition_columns)
            if all(col in adata_train.obs.columns for col in cond_cols):
                enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                
                # If we are doing regional zero-shot inference, we MUST fit the encoder on the FULL dataset
                # so the condition dimension matches the global model.
                if getattr(self.cfg.data, "target_region", None) is not None and not getattr(self.cfg.stages, "train_models", True):
                    import scanpy as sc
                    h5ad_path = self.cfg.data.brain_integrated_h5ad if self.cfg.data.use_integrated_data else self.cfg.data.gtex_brain_h5ad
                    adata_full = sc.read_h5ad(h5ad_path, backed='r')
                    enc.fit(adata_full.obs[cond_cols])
                else:
                    enc.fit(adata_train.obs[cond_cols])
                    
                train_cond_df = adata_train.obs[cond_cols]
                test_cond_df = adata_test.obs[cond_cols]
                conditions_train = torch.tensor(enc.transform(train_cond_df), dtype=torch.float32)
                conditions_test = torch.tensor(enc.transform(test_cond_df), dtype=torch.float32)"""

content = content.replace(old_block, new_block)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
