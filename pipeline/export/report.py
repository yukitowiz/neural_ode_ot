"""Report generation and text output utilities."""

import os
from typing import List
import numpy as np


def save_top_gene_ranks_text(
    adata_train,
    gene_rank_scores: np.ndarray,
    out_dir: str,
    top_n: int = 20,
    criterion: str = "variance",
) -> List[str]:
    """
    Save top N genes by the specified criterion score as text file.

    Returns: List of gene names in rank order
    """
    gene_rank_order = np.argsort(gene_rank_scores)[::-1]
    gene_ranked_names = [adata_train.var_names[i] for i in gene_rank_order]

    lines = [f"Top {top_n} genes by {criterion}:"]
    lines.append("=" * 60)
    for i, gene in enumerate(gene_ranked_names[:top_n], start=1):
        score = gene_rank_scores[gene_rank_order[i - 1]]
        lines.append(f"{i:02d}. {gene:<30} {criterion}={score:.6f}")

    txt_path = os.path.join(out_dir, f"top{top_n}_gene_ranks_{criterion}.txt")
    with open(txt_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    return gene_ranked_names
