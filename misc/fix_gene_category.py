import os

with open("pipeline/workflow.py", "r") as f:
    content = f.read()

# Replace loading
old_loading = """        # Load markers globally
        marker_data = json.load(open(self.cfg.data.known_plasticity_markers, "r"))
        known_markers = marker_data["markers"]
        self.logger.info(f"Known markers: {known_markers}")"""

new_loading = """        # Load markers globally
        marker_data = json.load(open(self.cfg.data.known_plasticity_markers, "r"))
        known_markers = marker_data["markers"]
        gene_to_category = {}
        if "categories" in marker_data:
            for category, genes in marker_data["categories"].items():
                for gene in genes:
                    gene_to_category[gene] = category
        self.logger.info(f"Known markers: {known_markers}")"""

content = content.replace(old_loading, new_loading)

# Add to _run_analysis_pipeline signatures
old_sig1 = """        global_metrics = self._run_analysis_pipeline(
            adata_train, adata_test, x_train, t_train, x_test, t_test, 
            global_out_dir, "GLOBAL", known_markers
        )"""
new_sig1 = """        global_metrics = self._run_analysis_pipeline(
            adata_train, adata_test, x_train, t_train, x_test, t_test, 
            global_out_dir, "GLOBAL", known_markers, gene_to_category
        )"""
content = content.replace(old_sig1, new_sig1)

old_sig2 = """                    region_out_dir,
                    region,
                    known_markers
                )"""
new_sig2 = """                    region_out_dir,
                    region,
                    known_markers,
                    gene_to_category
                )"""
content = content.replace(old_sig2, new_sig2)

old_def = """    def _run_analysis_pipeline(
        self, adata_train, adata_test, x_train, t_train, x_test, t_test, out_dir, prefix_name, known_markers
    ) -> dict:"""
new_def = """    def _run_analysis_pipeline(
        self, adata_train, adata_test, x_train, t_train, x_test, t_test, out_dir, prefix_name, known_markers, gene_to_category
    ) -> dict:"""
content = content.replace(old_def, new_def)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
