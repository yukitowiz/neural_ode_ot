import scanpy as sc
import pandas as pd
import numpy as np
import gseapy as gp
import argparse
import os

def generate_pathway_mask(h5ad_path: str, output_csv: str, library: str = "Reactome_2022"):
    print(f"Loading data from {h5ad_path}...")
    adata = sc.read_h5ad(h5ad_path)
    genes = adata.var_names.tolist()
    
    print(f"Downloading pathway library '{library}' via gseapy...")
    # Get the pathway dictionary {pathway_name: [gene1, gene2, ...]}
    pathway_dict = gp.get_library(name=library, organism='Human')
    
    # Initialize the mask matrix (Pathways x Genes)
    pathways = list(pathway_dict.keys())
    mask = pd.DataFrame(0, index=pathways, columns=genes, dtype=np.int8)
    
    print("Mapping genes to pathways...")
    mapped_pathways = 0
    for pathway, p_genes in pathway_dict.items():
        # Find which genes in our dataset belong to this pathway
        overlap = list(set(genes).intersection(p_genes))
        if len(overlap) > 0:
            mask.loc[pathway, overlap] = 1
            mapped_pathways += 1
            
    # Filter out pathways that have fewer than 3 genes in our dataset to reduce noise
    min_genes_per_pathway = 3
    valid_pathways = mask.sum(axis=1) >= min_genes_per_pathway
    mask = mask[valid_pathways]
    
    # Note: We MUST keep all gene columns, even if all 0, to match the neural network input layer shape.
    
    print(f"Generated mask with {mask.shape[0]} pathways and {mask.shape[1]} genes.")
    
    # Save
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    mask.to_csv(output_csv)
    print(f"Successfully saved to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", type=str, default="data/brain_aging_integrated_filtered.h5ad")
    parser.add_argument("--output", type=str, default="data/binn_reactome_mask.csv")
    parser.add_argument("--library", type=str, default="Reactome_2022")
    args = parser.parse_args()
    
    generate_pathway_mask(args.h5ad, args.output, args.library)
