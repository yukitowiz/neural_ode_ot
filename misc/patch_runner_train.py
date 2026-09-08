with open("runners/unified_pipeline_runner.py", "r") as f:
    content = f.read()

# Change cfg_global.stages.train_models = True to cfg_global.stages.train_models = cfg.stages.train_models
content = content.replace("cfg_global.stages.train_models = True", "cfg_global.stages.train_models = cfg.stages.train_models")

with open("runners/unified_pipeline_runner.py", "w") as f:
    f.write(content)
