from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd

from pipeline.analysis.discovery import (
    remove_linear_age_effect,
    fast_dtw_distance,
    compute_dtw_matrix_parallel,
    analyze_non_linear_discovery,
)
from pipeline.analysis.dim_reduction_validation import (
    calculate_pca_explained_variance,
    calculate_cophenetic_correlation,
    evaluate_dimension_reduction,
)


class TestNonLinearDiscovery(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_remove_linear_age_effect(self):
        # Create dummy data: 100 cells, 3 genes
        np.random.seed(42)
        t = np.linspace(10, 80, 100)
        
        # Gene 0: completely linear with respect to t
        # Gene 1: non-linear (sine wave)
        # Gene 2: random noise
        x = np.zeros((100, 3))
        x[:, 0] = 2.5 * t + 10.0 + np.random.normal(0, 0.1, 100)
        x[:, 1] = np.sin(t / 10.0) + np.random.normal(0, 0.1, 100)
        x[:, 2] = np.random.normal(0, 1.0, 100)

        # Before removing effect, correlation between gene 0 and t is very high
        corr_before = np.corrcoef(x[:, 0], t)[0, 1]
        self.assertGreater(abs(corr_before), 0.9)

        # Remove linear age effect
        residuals = remove_linear_age_effect(x, t)

        # After removing effect, correlation between residuals of gene 0 and t should be near 0
        corr_after = np.corrcoef(residuals[:, 0], t)[0, 1]
        self.assertAlmostEqual(corr_after, 0.0, places=7)

    def test_fast_dtw_distance(self):
        # Two identical sequences should have 0 distance
        s1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        s2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        dist = fast_dtw_distance(s1, s2)
        self.assertEqual(dist, 0.0)

        # Shifts in time (warping)
        s3 = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        s4 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 5.0])
        dist_warp = fast_dtw_distance(s3, s4)
        # DTW should align these with minimal cost
        self.assertLess(dist_warp, 2.0)

    def test_compute_dtw_matrix_parallel(self):
        # 4 genes, 10 timepoints
        np.random.seed(42)
        trajectories = np.random.random((4, 10))
        dtw_mat = compute_dtw_matrix_parallel(trajectories)
        
        self.assertEqual(dtw_mat.shape, (4, 4))
        # Diagonal should be zero
        for i in range(4):
            self.assertEqual(dtw_mat[i, i], 0.0)
            for j in range(4):
                self.assertEqual(dtw_mat[i, j], dtw_mat[j, i])

    def test_analyze_non_linear_discovery(self):
        # Setup dummy dataset
        # 50 cells, 5 genes
        np.random.seed(42)
        t_train = np.linspace(20, 70, 50)
        x_train = np.random.normal(0, 1, (50, 5))
        
        # NODE predicted trajectories: 30 timepoints, 5 genes
        mean_pred_x = np.random.normal(0, 1, (30, 5))
        gene_names = ["GeneA", "GeneB", "GeneC", "GeneD", "GeneE"]

        df_top, residuals, corr_matrix, dtw_matrix = analyze_non_linear_discovery(
            x_train=x_train,
            t_train=t_train,
            mean_pred_x=mean_pred_x,
            gene_names=gene_names,
            output_dir=self.test_dir,
            corr_threshold=0.5,
            top_k=3,
        )

        # Check shapes
        self.assertEqual(residuals.shape, (50, 5))
        self.assertEqual(corr_matrix.shape, (5, 5))
        self.assertEqual(dtw_matrix.shape, (5, 5))
        
        # Check output df
        self.assertIsInstance(df_top, pd.DataFrame)
        self.assertLessEqual(len(df_top), 3)
        self.assertTrue("discovery_score" in df_top.columns)
        self.assertTrue("residual_corr" in df_top.columns)

        # Check if CSV file was created
        csv_path = os.path.join(self.test_dir, "nonlinear_discovery_pairs.csv")
        self.assertTrue(os.path.exists(csv_path))

    def test_dim_reduction_validation(self):
        # 1. PCA variance check
        # Create correlated dummy data (20 genes, 10 features)
        np.random.seed(42)
        base = np.linspace(0, 10, 10)
        features = np.zeros((20, 10))
        for i in range(20):
            features[i] = base * (i % 3) + np.random.normal(0, 0.1, 10)
            
        pca_stats = calculate_pca_explained_variance(features)
        self.assertTrue("pc1_variance" in pca_stats)
        self.assertTrue("pc2_variance" in pca_stats)
        self.assertTrue("cumulative_variance" in pca_stats)
        self.assertGreater(pca_stats["cumulative_variance"], 0.8)  # highly structured

        # 2. Cophenetic correlation check
        # With clear structure, cophenetic correlation (Cosine) should be high
        cophen_r = calculate_cophenetic_correlation(features, metric="cosine")
        self.assertGreater(cophen_r, 0.5)

        # Dist matrix check
        np.random.seed(42)
        dist_mat = np.random.random((5, 5))
        dist_mat = (dist_mat + dist_mat.T) / 2.0
        np.fill_diagonal(dist_mat, 0.0)
        
        cophen_r_dist = calculate_cophenetic_correlation(dist_mat, is_dist_matrix=True)
        self.assertTrue(-1.0 <= cophen_r_dist <= 1.0)

        # 3. Overall evaluation
        metrics = evaluate_dimension_reduction(
            dynamic_features=features,
            dtw_matrix=dist_mat,
            output_dir=self.test_dir,
        )
        self.assertTrue("pca_cumulative_variance" in metrics)
        self.assertTrue("cophenetic_corr_cosine" in metrics)
        self.assertTrue("cophenetic_corr_dtw" in metrics)
        
        # Check report file
        report_path = os.path.join(self.test_dir, "dimension_reduction_report.md")
        self.assertTrue(os.path.exists(report_path))


if __name__ == "__main__":
    unittest.main()
