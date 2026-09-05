import re

with open("pipeline/workflow.py", "r") as f:
    content = f.read()

# Find the start of 2. Autoencoder
# We will insert the condition extraction right before it.
insertion_point = "        # ------------------------------------------------------------------\n        # 2. Autoencoder\n        # ------------------------------------------------------------------"

condition_code = """        # 1.5 Condition Vector Extraction
        conditions_train = None
        conditions_test = None
        if self.cfg.ae.use_condition or self.cfg.node.use_condition:
            from sklearn.preprocessing import OneHotEncoder
            import pandas as pd
            import torch
            
            cond_cols = self.cfg.node.condition_columns
            
            enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            train_cond_df = adata_train.obs[cond_cols]
            test_cond_df = adata_test.obs[cond_cols]
            
            conditions_train = torch.tensor(enc.fit_transform(train_cond_df), dtype=torch.float32)
            conditions_test = torch.tensor(enc.transform(test_cond_df), dtype=torch.float32)

"""
content = content.replace(insertion_point, condition_code + insertion_point)

# Update Autoencoder call
ae_call_old = """        ae_model, z0_train = train_autoencoder(
            x_train, t_train, self.cfg.ae, device=device
        )"""
ae_call_new = """        ae_model, z0_train = train_autoencoder(
            x_train, t_train, self.cfg.ae, device=device,
            conditions=conditions_train if self.cfg.ae.use_condition else None
        )"""
content = content.replace(ae_call_old, ae_call_new)

# Update NODE call
node_call_old = """        node_model = train_node(
            z0_train, t_obs_train, ot_trajs_train, self.cfg.node, device=device
        )"""
node_call_new = """        node_model = train_node(
            z0_train, t_obs_train, ot_trajs_train, self.cfg.node, device=device,
            conditions=conditions_train if self.cfg.node.use_condition else None
        )"""
content = content.replace(node_call_old, node_call_new)

# Update Neural ODE predictions
# Prediction 1: Test predictions
node_pred_test_old = """        pred_trajs_test = odeint(
            node_model, z0_test, t_obs_test, method=self.cfg.node.method
        )"""
node_pred_test_new = """        if self.cfg.node.use_condition and conditions_test is not None:
            from pipeline.core.models import ConditionedODERunner
            runner_test = ConditionedODERunner(node_model, conditions_test.to(device))
            pred_trajs_test = odeint(runner_test, z0_test, t_obs_test, method=self.cfg.node.method)
        else:
            pred_trajs_test = odeint(node_model, z0_test, t_obs_test, method=self.cfg.node.method)"""
content = content.replace(node_pred_test_old, node_pred_test_new)

# Prediction 2: Train continuous predictions
node_pred_train_cont_old = """        pred_trajs_train_continuous = odeint(
            node_model, z0_train, t_continuous, method=self.cfg.node.method
        )"""
node_pred_train_cont_new = """        if self.cfg.node.use_condition and conditions_train is not None:
            runner_train = ConditionedODERunner(node_model, conditions_train.to(device))
            pred_trajs_train_continuous = odeint(runner_train, z0_train, t_continuous, method=self.cfg.node.method)
        else:
            pred_trajs_train_continuous = odeint(node_model, z0_train, t_continuous, method=self.cfg.node.method)"""
content = content.replace(node_pred_train_cont_old, node_pred_train_cont_new)

# Prediction 3: Forward check predictions
node_pred_forward_old = """        pred_trajs_forward = odeint(
            node_model, z0_train, t_forward, method=self.cfg.node.method
        )"""
node_pred_forward_new = """        if self.cfg.node.use_condition and conditions_train is not None:
            runner_train = ConditionedODERunner(node_model, conditions_train.to(device))
            pred_trajs_forward = odeint(runner_train, z0_train, t_forward, method=self.cfg.node.method)
        else:
            pred_trajs_forward = odeint(node_model, z0_train, t_forward, method=self.cfg.node.method)"""
content = content.replace(node_pred_forward_old, node_pred_forward_new)


with open("pipeline/workflow.py", "w") as f:
    f.write(content)

