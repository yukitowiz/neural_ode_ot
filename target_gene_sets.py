"""
Shared curated target gene definitions for the neural_ode_ot experiments.

This module centralizes the biological marker sets used by both
`train_timeseries_uncertainty_v11.py` and `train_timeseries_uncertainty_merged.py`
so the two scripts stay aligned.

The sets are intentionally concise and grouped by broad biological theme:
- plasticity
- synapse
- development
- aging_stress
- glia_inflammation
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, List, Tuple


TARGET_GENE_GROUPS: Dict[str, List[str]] = OrderedDict(
    [
        (
            "plasticity",
            [
                "BDNF",
                "NTRK2",
                "ARC",
                "EGR1",
                "FOS",
                "JUN",
                "NPAS4",
                "CAMK2A",
                "CAMK2B",
            ],
        ),
        (
            "synapse",
            [
                "SYN1",
                "SYN2",
                "SYP",
                "DLG4",
                "HOMER1",
                "SHANK3",
                "GRIN1",
                "GRIA1",
                "GRIA2",
            ],
        ),
        (
            "development",
            [
                "DCX",
                "NEUROD1",
                "SOX2",
                "RBFOX3",
                "MAP2",
                "STMN2",
                "TUBB3",
            ],
        ),
        (
            "aging_stress",
            [
                "REST",
                "SIRT1",
                "FOXO3",
                "TP53",
                "HSPA1A",
                "DNAJB1",
                "TERT",
            ],
        ),
        (
            "glia_inflammation",
            [
                "GFAP",
                "AIF1",
                "CX3CR1",
                "TREM2",
                "APOE",
                "CLU",
            ],
        ),
    ]
)


DEFAULT_TARGET_MARKERS: List[str] = list(
    dict.fromkeys(gene for genes in TARGET_GENE_GROUPS.values() for gene in genes)
)


def iter_target_genes():
    """
    Yield (group_name, gene_name) pairs in a stable order.
    """
    for group_name, genes in TARGET_GENE_GROUPS.items():
        for gene in genes:
            yield group_name, gene


def flatten_target_genes() -> List[str]:
    """
    Return the deduplicated list of all target genes.
    """
    return list(DEFAULT_TARGET_MARKERS)


def iter_target_genes_within_data(var_names: Iterable[str]) -> List[Tuple[str, str, int]]:
    """
    Return present target genes ordered by category and within-category rank.

    Each item is (group_name, gene_name, within_group_rank), where within_group_rank
    is 1-based among the genes present in the supplied data.
    """
    var_set = set(var_names)
    ordered = []
    for group_name, genes in TARGET_GENE_GROUPS.items():
        present = [g for g in genes if g in var_set]
        for rank, gene in enumerate(present, start=1):
            ordered.append((group_name, gene, rank))
    return ordered


def genes_in_data(var_names) -> Dict[str, List[str]]:
    """
    Filter the shared target gene groups against an AnnData var_names-like object.

    Parameters
    ----------
    var_names:
        Iterable or index-like collection of gene names.

    Returns
    -------
    Dict[str, List[str]]
        Grouped target genes that are present in the dataset.
    """
    present = {}
    var_set = set(var_names)
    for group_name, genes in TARGET_GENE_GROUPS.items():
        matched = [g for g in genes if g in var_set]
        if matched:
            present[group_name] = matched
    return present


def target_marker_set_name() -> str:
    """
    Return the canonical name of the curated target marker set.
    """
    return "curated_neuroplasticity_v1"


def summary_header_lines() -> List[str]:
    """
    Return a compact, publication-style header block for summary outputs.
    """
    return [
        "=== Rank summary ===",
        f"Target marker set: {target_marker_set_name()}",
    ]
