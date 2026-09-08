import re

with open("runners/unified_pipeline_runner.py", "r") as f:
    content = f.read()

new_logic = """
    if getattr(cfg.data, "global_model_regional_inference", False):
        import copy
        import scanpy as sc
        
        # 1. Run Global Training
        cfg_global = copy.deepcopy(cfg)
        cfg_global.output_dir = os.path.join(base_out_dir, "global")
        cfg_global.data.target_region = None
        cfg_global.stages.train_models = True
        cfg_global.stages.run_inference = False
        print(f"\n{'='*50}\n[INFO] Starting GLOBAL Model Training\n{'='*50}")
        NeuralODEPipeline(cfg_global).run()

        # 2. Run Regional Inference
        print("[INFO] Extracting unique regions for region-specific zero-shot inference...")
        h5ad_path = cfg.data.brain_integrated_h5ad if cfg.data.use_integrated_data else cfg.data.gtex_brain_h5ad
        adata_tmp = sc.read_h5ad(h5ad_path, backed='r')
        regions = adata_tmp.obs[cfg.data.region_column].unique()
        
        for region in regions:
            safe_region = str(region).replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_").lower()
            cfg_region = copy.deepcopy(cfg)
            cfg_region.output_dir = os.path.join(base_out_dir, safe_region)
            cfg_region.data.target_region = region
            cfg_region.stages.train_models = False
            cfg_region.stages.run_inference = True
            cfg_region.model_load_dir = os.path.join(cfg_global.output_dir, "checkpoints")
            
            print(f"\n{'='*50}\n[INFO] Starting Zero-Shot Inference for REGION: {region}\n{'='*50}")
            try:
                NeuralODEPipeline(cfg_region).run()
            except Exception as e:
                print(f"[ERROR] Inference failed for region {region}: {e}")

    elif getattr(cfg.data, "run_per_region", False):
"""

content = content.replace("    if getattr(cfg.data, \"run_per_region\", False):", new_logic)

with open("runners/unified_pipeline_runner.py", "w") as f:
    f.write(content)
