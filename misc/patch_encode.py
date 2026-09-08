with open("pipeline/workflow.py", "r") as f:
    content = f.read()

old_block = """                    if getattr(self.cfg.ae, "use_condition", False) and conditions_test is not None:
                        z_test = ae_model.encode(x_test.to(self.cfg.device), conditions_test.to(self.cfg.device)).cpu()
                    else:
                        is_transformer = isinstance(ae_model, (TimeAwareAutoencoder, TimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedTimeAwareTransformer))
                        if is_transformer:
                            z_test = ae_model.encode(x_test.to(self.cfg.device), t_test.unsqueeze(0).unsqueeze(-1).to(self.cfg.device)).cpu()
                        else:
                            z_test = ae_model.encode(x_test.to(self.cfg.device)).cpu()"""

from pipeline.core.models import VariationalAutoencoder

new_block = """                    from pipeline.core.models import VariationalAutoencoder, TimeAwareAutoencoder, TimeAwareTransformer, ConditionedTimeAwareAutoencoder, ConditionedTimeAwareTransformer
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
                        z_test = ae_model.encode(xt, tt).cpu()"""

content = content.replace(old_block, new_block)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
