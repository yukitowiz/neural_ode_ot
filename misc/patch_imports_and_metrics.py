import re

with open("pipeline/workflow.py", "r") as f:
    content = f.read()

# 1. Gather all inline imports to move
inline_imports = [
    "from pipeline.core.models import train_autoencoder, train_node",
    "from pipeline.core.models import TimeAwareTransformer, TimeAwareAutoencoder, VariationalAutoencoder, RobustCellAutoencoder",
    "from pipeline.core.models import ConditionedTimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedAutoencoder",
    "from pipeline.core.models import VectorFieldNet, ConditionedVectorFieldNet, ConditionedODERunner",
    "from pipeline.core.models import VariationalAutoencoder, TimeAwareAutoencoder, TimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedTimeAwareTransformer",
    "from scipy.interpolate import interp1d",
    "from sklearn.metrics.pairwise import pairwise_distances",
    "from pipeline.visualization import plot_umap_kinematic_clusters",
    "from pipeline.analysis.causal import granger_causality_matrix",
    "from pipeline.visualization import plot_causal_network",
    "from pipeline.analysis.regional import run_all_regional_analyses"
]

# Remove the inline imports from the file
for imp in inline_imports:
    content = re.sub(r'^[ \t]*' + re.escape(imp) + r'\n', '', content, flags=re.MULTILINE)

# Add them to the top block (around line 65)
top_imports = "\n".join([
    "from pipeline.core.models import train_autoencoder, train_node, TimeAwareTransformer, TimeAwareAutoencoder, VariationalAutoencoder, RobustCellAutoencoder, ConditionedTimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedAutoencoder, VectorFieldNet, ConditionedVectorFieldNet, ConditionedODERunner",
    "from scipy.interpolate import interp1d",
    "from sklearn.metrics.pairwise import pairwise_distances",
    "from pipeline.visualization import plot_umap_kinematic_clusters, plot_causal_network",
    "from pipeline.analysis.regional import run_all_regional_analyses"
])

content = content.replace("from pipeline.visualization import (", top_imports + "\n\nfrom pipeline.visualization import (")

# 2. Fix the metrics evaluation block
old_metrics = """        if self.cfg.stages.evaluate_metrics:
            self.logger.info("Evaluating metrics")
            # We now evaluate against x_train (the full lifespan) instead of x_test (the historical 30-40 holdout)
            metrics = compute_all_metrics(pred_x_node, x_train.numpy())
            
            if mean_pred_x is not None:
                # Interpolate the predicted continuous trajectory to the exact ages of the full cell population
                f_interp = interp1d(t_continuous.numpy(), mean_pred_x, axis=0, fill_value="extrapolate")
                pred_at_test = f_interp(t_train.numpy())  # [cells, genes]
                traj_metrics = compute_trajectory_metrics(pred_at_test, x_train.numpy())
                metrics.update(traj_metrics)"""

new_metrics = """        if self.cfg.stages.evaluate_metrics:
            self.logger.info("Evaluating metrics on training data")
            metrics = compute_all_metrics(pred_x_node, x_train.numpy())
            
            if mean_pred_x is not None:
                # Interpolate the predicted continuous trajectory to the exact ages of the full cell population
                f_interp = interp1d(t_continuous.numpy(), mean_pred_x, axis=0, fill_value="extrapolate")
                pred_at_train = f_interp(t_train.numpy())  # [cells, genes]
                traj_metrics = compute_trajectory_metrics(pred_at_train, x_train.numpy())
                metrics.update(traj_metrics)
                
                # If the user explicitly held out data for evaluation (are_all_data_used_for_train=False)
                if not getattr(self.cfg.data, "are_all_data_used_for_train", True) and len(x_test) > 0:
                    self.logger.info("Evaluating metrics on test (hold-out) data")
                    pred_at_test = f_interp(t_test.numpy())
                    test_traj_metrics = compute_trajectory_metrics(pred_at_test, x_test.numpy())
                    metrics.update({f"test_{k}": v for k, v in test_traj_metrics.items()})"""

content = content.replace(old_metrics, new_metrics)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
