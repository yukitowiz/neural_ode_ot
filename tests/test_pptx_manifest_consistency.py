"""Manifest-driven PPTX live-data consistency & zero-cherry-picking tests (zero hardcoded metrics)."""

from __future__ import annotations

import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.paper_manifest import PaperManifest

ARCHIVE_MARKERS = (
    "LEGACY ARCHIVE",
    "ARCHIVE ·",
    "ARCHIVED PRE-MERGE",
)

REGIONS = ("dfc", "mfc", "ocx", "str", "hip", "amy", "cbc", "cb")
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_NOTES_REL_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide"


def _extract_xml_text(xml_bytes: bytes) -> str:
    root = ET.fromstring(xml_bytes)
    parts: list[str] = []
    for el in root.iter():
        if el.tag == f"{{{_A_NS}}}t" and el.text:
            parts.append(el.text)
        elif el.tag == f"{{{_A_NS}}}p":
            parts.append("\n")
    return "".join(parts)


def _iter_ordered_slides_with_notes(pptx_path: Path) -> list[tuple[int, str, str]]:
    """Return `(1-based slide_num, slide_shape_text, speaker_notes_text)` in presentation order."""
    with zipfile.ZipFile(pptx_path, "r") as zf:
        pres_root = ET.fromstring(zf.read("ppt/presentation.xml"))
        pres_rels_root = ET.fromstring(zf.read("ppt/_rels/presentation.xml.rels"))

        rid_to_target = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in pres_rels_root.findall(f"{{{_REL_NS}}}Relationship")
        }

        slides_out: list[tuple[int, str, str]] = []
        r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        sld_ids = pres_root.findall(
            ".//{http://schemas.openxmlformats.org/presentationml/2006/main}sldId"
        )
        for idx, sld_id in enumerate(sld_ids, start=1):
            rid = sld_id.attrib[f"{{{r_ns}}}id"]
            target = rid_to_target[rid].lstrip("/")
            if not target.startswith("ppt/"):
                target = f"ppt/{target}"

            slide_text = _extract_xml_text(zf.read(target))
            slide_rels_path = f"ppt/slides/_rels/{Path(target).name}.rels"
            notes_text = ""
            if slide_rels_path in zf.namelist():
                s_rels = ET.fromstring(zf.read(slide_rels_path))
                for rel in s_rels.findall(f"{{{_REL_NS}}}Relationship"):
                    if rel.attrib.get("Type") == _NOTES_REL_TYPE:
                        raw_path = str((Path("ppt/slides") / rel.attrib["Target"])).replace("\\", "/")
                        resolved: list[str] = []
                        for seg in raw_path.split("/"):
                            if seg == "..":
                                if resolved:
                                    resolved.pop()
                            elif seg and seg != ".":
                                resolved.append(seg)
                        n_zip_path = "/".join(resolved)
                        if n_zip_path in zf.namelist():
                            notes_text = _extract_xml_text(zf.read(n_zip_path))
                        break
            slides_out.append((idx, slide_text, notes_text))
        return slides_out


def _count_provenance_records(obj: Any) -> int:
    if isinstance(obj, dict):
        if "value" in obj and "source_file" in obj:
            return 1
        return sum(_count_provenance_records(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_provenance_records(v) for v in obj)
    return 0


def _load_live_metrics(manifest: PaperManifest) -> dict[str, Any]:
    flagship_dir = manifest.get_path("flagship_output_dir")
    prov_json_path = manifest.get_path("manuscript_dir") / "provenance_tables.json"

    p1_df = pd.read_csv(flagship_dir / "pillar1_9scope_benchmark.csv")
    node_rows = p1_df[p1_df["model"].str.contains("exp_033", case=False, na=False)]
    assert not node_rows.empty, "Could not locate flagship exp_033 rows in pillar1_9scope_benchmark.csv"
    node_by_scope = node_rows.set_index("scope")

    reg_emds = np.array([float(node_by_scope.loc[r, "emd"]) for r in REGIONS], dtype=float)
    reg_ns = np.array([float(node_by_scope.loc[r, "n_real_donors"]) for r in REGIONS], dtype=float)
    sample_wt_emd = float(np.sum((reg_ns / reg_ns.sum()) * reg_emds))

    vel = json.loads((flagship_dir / "system_wide_velocity_audit.json").read_text(encoding="utf-8"))
    vs = vel.get("summary_stats", vel.get("summary", vel))
    mid_age = float(vs["vx_midlife_peak_age"])

    # Cluster count from live PAGA/Leiden artifacts
    n_leiden = None
    for cand in (
        flagship_dir / "s14_paga_metrics.json",
        flagship_dir / "unified_raw_l1_leiden_audit.json",
    ):
        if cand.exists():
            d = json.loads(cand.read_text(encoding="utf-8"))
            for key in ("n_clusters", "k_leiden", "n_leiden_clusters"):
                if key in d and isinstance(d[key], (int, float)):
                    n_leiden = int(d[key])
                    break
            if n_leiden is None and isinstance(d.get("summary"), dict):
                for key in ("n_clusters", "k_leiden", "n_leiden_clusters"):
                    if key in d["summary"]:
                        n_leiden = int(d["summary"][key])
                        break
        if n_leiden is not None:
            break

    prov_count = _count_provenance_records(json.loads(prov_json_path.read_text(encoding="utf-8")))

    return {
        "global_emd": float(node_by_scope.loc["global", "emd"]),
        "per_region_emd": {r: float(node_by_scope.loc[r, "emd"]) for r in REGIONS},
        "unweighted_8reg_emd": float(reg_emds.mean()),
        "sample_weighted_8reg_emd": sample_wt_emd,
        "8reg_pca": float(np.mean([float(node_by_scope.loc[r, "pca_manifold_dist_mean"]) for r in REGIONS])),
        "8reg_smooth": float(np.mean([float(node_by_scope.loc[r, "smoothness"]) for r in REGIONS])),
        "8reg_cov": float(np.mean([float(node_by_scope.loc[r, "top200_gene_cov_corr"]) for r in REGIONS])),
        "global_cov": float(node_by_scope.loc["global", "top200_gene_cov_corr"]),
        "midlife_peak_age": mid_age,
        "n_leiden": n_leiden,
        "provenance_records": prov_count,
        "all_table_values_4dp": set(
            f"{float(v):.4f}"
            for v in p1_df["emd"].dropna().tolist() + p1_df["top200_gene_cov_corr"].dropna().tolist()
        ),
    }


def _active_pptx_path(manifest: PaperManifest) -> Path:
    docs_dir = manifest.get_path("manuscript_dir").parent
    return docs_dir / "2027xxxx_short_progress.pptx"


def test_main_p07_matches_live_manifest_csv_zero_cherry_picking() -> None:
    manifest = PaperManifest.load()
    pptx_path = _active_pptx_path(manifest)
    if not pptx_path.exists():
        pytest.skip(f"Missing generated deck: {pptx_path}")

    live = _load_live_metrics(manifest)
    slides = _iter_ordered_slides_with_notes(pptx_path)
    assert len(slides) >= 7
    slide_num, shape_txt, notes_txt = slides[6]
    assert slide_num == 7

    upper_txt = shape_txt.upper()
    for scope in ("GLOBAL", "DFC", "MFC", "OCX", "STR", "HIP", "AMY", "CBC", "CB"):
        assert scope in upper_txt, f"Main p.07 missing scope {scope!r}"
    assert "Sample-Weighted" in shape_txt, "Main p.07 missing Sample-Weighted 8-region EMD row"
    assert "Unweighted" in shape_txt, "Main p.07 missing Unweighted 8-region EMD row"
    assert "COMPLETE 9-SCOPE TABLE (ZERO SELECTION)" in upper_txt

    # Every RC-NODE value on Main p.07 must match live manifest CSV dynamically (zero hardcoded numbers!)
    expected_strings = [
        f"{live['global_emd']:.4f}",
        f"{live['sample_weighted_8reg_emd']:.4f}",
        f"{live['unweighted_8reg_emd']:.4f}",
        f"{live['8reg_pca']:.2f}",
        f"{live['8reg_smooth']:.2f}",
        f"{live['8reg_cov']:.4f}",
        f"{live['global_cov']:.4f}",
        *[f"{live['per_region_emd'][r]:.4f}" for r in REGIONS],
    ]
    for s in expected_strings:
        assert s in shape_txt, f"Main p.07 missing live manifest metric {s!r}"

    assert "【日本語ノート】" in notes_txt and "[English Notes]" in notes_txt


def test_active_slides_match_live_manifest_and_have_no_unpatched_v1_drift() -> None:
    manifest = PaperManifest.load()
    pptx_path = _active_pptx_path(manifest)
    if not pptx_path.exists():
        pytest.skip(f"Missing generated deck: {pptx_path}")

    live = _load_live_metrics(manifest)
    slides = _iter_ordered_slides_with_notes(pptx_path)

    # 1. Positive live-value checks on key active slides (computed dynamically from manifest)
    by_num = {num: (st, nt) for num, st, nt in slides}
    assert f"{live['global_emd']:.4f}" in by_num[4][0], "Main p.04 missing live Global EMD"
    assert f"{live['global_emd']:.4f}" in by_num[8][0], "Main p.08 missing live Global EMD"
    assert f"{live['provenance_records']:,}" in by_num[23][0], "Main p.23 missing live provenance count"
    assert f"{live['midlife_peak_age']:.1f}y" in by_num[62][0], "App A p.62 missing live midlife peak age"
    if live["n_leiden"] is not None:
        for pno in (4, 14, 15, 51, 62, 63):
            assert str(live["n_leiden"]) in by_num[pno][0], (
                f"Active slide p.{pno:02d} missing live cluster count {live['n_leiden']}"
            )

    # 2. Dynamic cross-manifest drift check vs archived v1/paper_manifest.yaml (ZERO hardcoded literals!)
    v1_manifest_path = REPO_ROOT / "v1" / "paper_manifest.yaml"
    if not v1_manifest_path.exists():
        return

    v1_live = _load_live_metrics(PaperManifest.load(v1_manifest_path))
    # Build drift pairs dynamically ONLY where v1 formatted value != active formatted value
    # and does not legitimately appear as any other baseline value in the active benchmark CSV
    drift_tokens: list[tuple[str, str, str]] = []
    comparisons = [
        ("global_emd", f"{v1_live['global_emd']:.4f}", f"{live['global_emd']:.4f}"),
        ("unweighted_8reg_emd", f"{v1_live['unweighted_8reg_emd']:.4f}", f"{live['unweighted_8reg_emd']:.4f}"),
        ("8reg_pca", f"{v1_live['8reg_pca']:.2f}", f"{live['8reg_pca']:.2f}"),
        ("8reg_smooth", f"{v1_live['8reg_smooth']:.2f}", f"{live['8reg_smooth']:.2f}"),
        ("8reg_cov", f"{v1_live['8reg_cov']:.4f}", f"{live['8reg_cov']:.4f}"),
        ("global_cov", f"{v1_live['global_cov']:.4f}", f"{live['global_cov']:.4f}"),
        ("midlife_peak_age", f"{v1_live['midlife_peak_age']:.1f}y", f"{live['midlife_peak_age']:.1f}y"),
        ("provenance_records", f"{v1_live['provenance_records']:,}", f"{live['provenance_records']:,}"),
    ]
    if v1_live["n_leiden"] is not None and live["n_leiden"] is not None:
        comparisons.extend(
            [
                ("leiden_dash", f"{v1_live['n_leiden']}-module", f"{live['n_leiden']}-module"),
                ("leiden_cap", f"{v1_live['n_leiden']}-Module", f"{live['n_leiden']}-Module"),
                ("leiden_sp", f"{v1_live['n_leiden']} Leiden", f"{live['n_leiden']} Leiden"),
            ]
        )

    for label, old_s, new_s in comparisons:
        if old_s != new_s and old_s not in live["all_table_values_4dp"]:
            drift_tokens.append((label, old_s, new_s))

    violations: list[str] = []
    for slide_num, shape_txt, notes_txt in slides:
        combined = f"{shape_txt}\n{notes_txt}"
        if any(marker in combined for marker in ARCHIVE_MARKERS):
            continue
        for label, old_s, new_s in drift_tokens:
            if old_s in shape_txt:
                violations.append(
                    f"p.{slide_num:03d} [slide] unpatched {label}: found {old_s!r} (live={new_s!r})"
                )
            if old_s in notes_txt:
                violations.append(
                    f"p.{slide_num:03d} [notes] unpatched {label}: found {old_s!r} (live={new_s!r})"
                )

    assert not violations, "Manifest-vs-PPTX drift detected on active slides:\n" + "\n".join(violations)
