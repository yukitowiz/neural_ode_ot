with open("pipeline/workflow.py", "r") as f:
    content = f.read()

# Decoding in Phase 3
old_decode_test = "            pred_x_test = ae_model.decode(pred_trajs_test).cpu().numpy()"
new_decode_test = """            if self.cfg.ae.use_condition and conditions_test is not None:
                # We need to expand conditions to match trajectory time steps (pred_trajs_test shape: [T, N, D])
                cond_expanded = conditions_test.to(device).unsqueeze(0).expand(pred_trajs_test.size(0), -1, -1)
                pred_x_test = ae_model.decode(pred_trajs_test, cond_expanded).cpu().numpy()
            else:
                pred_x_test = ae_model.decode(pred_trajs_test).cpu().numpy()"""
content = content.replace(old_decode_test, new_decode_test)

old_decode_train = "        x_traj = ae_model.decode(pred_trajs_train_continuous).cpu().numpy()"
new_decode_train = """        if self.cfg.ae.use_condition and conditions_train is not None:
            cond_expanded = conditions_train.to(device).unsqueeze(0).expand(pred_trajs_train_continuous.size(0), -1, -1)
            x_traj = ae_model.decode(pred_trajs_train_continuous, cond_expanded).cpu().numpy()
        else:
            x_traj = ae_model.decode(pred_trajs_train_continuous).cpu().numpy()"""
content = content.replace(old_decode_train, new_decode_train)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
