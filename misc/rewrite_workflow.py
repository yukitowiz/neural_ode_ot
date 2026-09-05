import os

with open("pipeline/workflow.py", "r") as f:
    content = f.read()

parts = content.split("    def run(self) -> dict:")

header = parts[0]
run_body = parts[1]

# We want to separate the data loading from the rest of the body.
# Run body starts at line 204.
lines = run_body.split("\n")

# Find the end of data loading:
# It's right before "        # ------------------------------------------------------------------"
# Phase 1.5 starts with:
#         # ------------------------------------------------------------------
#         # 1.5 TCA Integration (Optional Phase 1)

idx_tca = -1
for i, line in enumerate(lines):
    if "1.5 TCA Integration" in line:
        idx_tca = i - 1  # Get the separating line
        break

if idx_tca == -1:
    print("Could not find TCA block")
    exit(1)

new_run = """    def run(self) -> dict:
        # ------------------------------------------------------------------
        # 1. Data
        # ------------------------------------------------------------------
        self.logger.info("Loading data")
        adata_train, adata_test, x_train, t_train, x_test, t_test = load_data(
            self.cfg.data
        )
        self.logger.info(
            f"Data loaded: x_train.shape={x_train.shape}, t_train.shape={t_train.shape}, x_test.shape={x_test.shape}, t_test.shape={t_test.shape}"
        )
        
        # Load markers globally
        marker_data = json.load(open(self.cfg.data.known_plasticity_markers, "r"))
        known_markers = marker_data["markers"]
        self.logger.info(f"Known markers: {known_markers}")

        # Run global
        global_out_dir = os.path.join(self.cfg.output_dir, "global")
        global_metrics = self._run_analysis_pipeline(
            adata_train, adata_test, x_train, t_train, x_test, t_test, 
            global_out_dir, "GLOBAL", known_markers
        )

        if self.cfg.data.run_per_region:
            regions = adata_train.obs[self.cfg.data.region_column].unique()
            for region in regions:
                safe_region_name = region.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_").lower()
                region_out_dir = os.path.join(self.cfg.output_dir, safe_region_name)
                
                mask_train = adata_train.obs[self.cfg.data.region_column] == region
                mask_test = adata_test.obs[self.cfg.data.region_column] == region
                
                if mask_train.sum() < 10:
                    self.logger.warning(f"Skipping region {region} due to insufficient samples")
                    continue
                
                self.logger.info(f"Running per-region analysis for: {region}")
                self._run_analysis_pipeline(
                    adata_train[mask_train].copy(),
                    adata_test[mask_test].copy(),
                    x_train[mask_train],
                    t_train[mask_train],
                    x_test[mask_test],
                    t_test[mask_test],
                    region_out_dir,
                    region,
                    known_markers
                )
        return global_metrics

    def _run_analysis_pipeline(
        self, adata_train, adata_test, x_train, t_train, x_test, t_test, out_dir, prefix_name, known_markers
    ) -> dict:
        self.logger.info(f"=== Starting Analysis for: {prefix_name} ===")

        # Create output subdirectories
        plots_dir = os.path.join(out_dir, "plots")
        clusters_dir = os.path.join(plots_dir, "clusters")
        kinematics_dir = os.path.join(plots_dir, "kinematics")
        markers_dir = os.path.join(plots_dir, "markers")

        Path(plots_dir).mkdir(parents=True, exist_ok=True)
        Path(clusters_dir).mkdir(parents=True, exist_ok=True)
        Path(kinematics_dir).mkdir(parents=True, exist_ok=True)
        Path(markers_dir).mkdir(parents=True, exist_ok=True)

        # Print output directory explicitly
        self.logger.info(f"Output directory: {os.path.abspath(out_dir)}")
"""

analysis_pipeline_body = "\n".join(lines[idx_tca:])

with open("pipeline/workflow.py", "w") as f:
    f.write(header + new_run + "\n" + analysis_pipeline_body)

