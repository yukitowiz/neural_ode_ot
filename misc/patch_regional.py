import re

with open("pipeline/analysis/regional.py", "r") as f:
    content = f.read()

# Replace run_all_regional_analyses to save raw expression plots and use string names
old_func = """        # Plot top divergent genes over time
        plt.figure(figsize=(10, 6))
        for idx in top_indices[:5]: # Plot top 5
            plt.plot(t_steps.cpu().numpy(), delta_x[:, idx].cpu().numpy(), label=gene_names[idx])
        plt.title(f"Trajectory Divergence ({cat_a} - {cat_b})")
        plt.xlabel("Age")
        plt.ylabel("Expression Difference")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"divergence_plot_{pair_name}.png")
        plt.close()"""

new_func = """        # Plot top divergent genes over time (Difference)
        plt.figure(figsize=(10, 6))
        for idx in top_indices[:5]: # Plot top 5
            plt.plot(t_steps.cpu().numpy(), delta_x[:, idx].cpu().numpy(), label=gene_names[idx])
        plt.title(f"Trajectory Divergence ({cat_a} - {cat_b})")
        plt.xlabel("Age")
        plt.ylabel("Expression Difference")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"divergence_plot_{pair_name}.png")
        plt.close()
        
        # Plot top divergent genes over time (Absolute Expression Overlay)
        plt.figure(figsize=(10, 6))
        colors = plt.cm.tab10.colors
        for i, idx in enumerate(top_indices[:5]): # Plot top 5
            c = colors[i % len(colors)]
            gene = gene_names[idx]
            plt.plot(t_steps.cpu().numpy(), z_a[:, idx].cpu().numpy(), label=f"{gene} ({cat_a})", color=c, linestyle='-')
            plt.plot(t_steps.cpu().numpy(), z_b[:, idx].cpu().numpy(), label=f"{gene} ({cat_b})", color=c, linestyle='--')
        plt.title(f"Absolute Expression Trajectories ({cat_a} vs {cat_b})")
        plt.xlabel("Age")
        plt.ylabel("Expression Level (Normalized)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(output_dir / f"absolute_expression_plot_{pair_name}.png")
        plt.close()"""

content = content.replace(old_func, new_func)

with open("pipeline/analysis/regional.py", "w") as f:
    f.write(content)

# We also need to fix `workflow.py` to pass actual string names instead of `Condition_N`
with open("pipeline/workflow.py", "r") as f:
    wf_content = f.read()

old_cond = """                for i in range(len(unique_conds)):
                    cat_name = f"Condition_{i}"
                    categories.append(cat_name)
                    cond_tensors_dict[cat_name] = unique_conds[i].unsqueeze(0)"""

new_cond = """                # Try to load condition encoder to get real string names
                cond_encoder_path = os.path.join(self.cfg.data.data_root, "condition_encoder.pkl")
                if not os.path.exists(cond_encoder_path):
                    cond_encoder_path = os.path.join(checkpoint_dir, "condition_encoder.pkl")
                
                real_names = None
                try:
                    import pickle
                    if os.path.exists(cond_encoder_path):
                        with open(cond_encoder_path, "rb") as f:
                            enc = pickle.load(f)
                            real_names = enc.categories_[0]
                except Exception as e:
                    self.logger.warning(f"Could not load condition encoder for names: {e}")

                for i in range(len(unique_conds)):
                    if real_names is not None and i < len(real_names):
                        cat_name = str(real_names[i])
                    else:
                        cat_name = f"Condition_{i}"
                    categories.append(cat_name)
                    cond_tensors_dict[cat_name] = unique_conds[i].unsqueeze(0)"""

wf_content = wf_content.replace(old_cond, new_cond)

with open("pipeline/workflow.py", "w") as f:
    f.write(wf_content)
