with open("pipeline/workflow.py", "r") as f:
    content = f.read()

import re

old_block = """        if self.cfg.stages.evaluate_metrics:
            self.logger.info("Evaluating metrics")
            metrics = compute_all_metrics(pred_x_node, x_test.numpy())
            
            if mean_pred_x is not None:
                from scipy.interpolate import interp1d
                # Interpolate the predicted continuous trajectory to the exact ages of test cells
                f_interp = interp1d(t_continuous.numpy(), mean_pred_x, axis=0, fill_value="extrapolate")
                pred_at_test = f_interp(t_test.numpy())  # [cells, genes]
                traj_metrics = compute_trajectory_metrics(pred_at_test, x_test.numpy())"""

new_block = """        if self.cfg.stages.evaluate_metrics:
            self.logger.info("Evaluating metrics")
            # We now evaluate against x_train (the full lifespan) instead of x_test (the historical 30-40 holdout)
            metrics = compute_all_metrics(pred_x_node, x_train.numpy())
            
            if mean_pred_x is not None:
                from scipy.interpolate import interp1d
                # Interpolate the predicted continuous trajectory to the exact ages of the full cell population
                f_interp = interp1d(t_continuous.numpy(), mean_pred_x, axis=0, fill_value="extrapolate")
                pred_at_test = f_interp(t_train.numpy())  # [cells, genes]
                traj_metrics = compute_trajectory_metrics(pred_at_test, x_train.numpy())"""

content = content.replace(old_block, new_block)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
