#!/usr/bin/env python3
"""
pipeline/paper_manifest.py

Single-Source-of-Truth run & path resolver for the paper reproducibility
pipeline (Bimodality Audit -> Flagship Biological Suite -> Gap-Closure Suite ->
Provenance Catalog & Auto-Tables -> 24 Publication Figures -> Verifier).

Designed for clean maintenance and zero-code-edit swapping when experiments
are re-run:
  - Pin exact runs in `experiments/paper_manifest.yaml` for deterministic
    reproduction of a published paper.
  - Set any entry to `"auto"` or pass `--resolve-mode latest` to automatically
    discover the lexicographically newest valid run on disk.
  - Override any path, alias, or run entry ad hoc via CLI `--set key=value`
    (e.g., `--set runs.exp_033_conditional_node_improved=<NEW_DIR>` or
    `--set paths.figures_output_dir=figures/paper_v2`).
"""

from __future__ import annotations

import argparse
import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "v2" / "paper_manifest.yaml"

VALID_RESOLVE_MODES = ("manifest", "latest")


def _find_latest_run_on_disk(
    exp_id: str,
    repo_root: Path,
    require_ckpt: bool = False,
    subdir: str | None = None,
    require_ae_ckpt: bool = False,
    search_roots: list[Path] | None = None,
) -> Path | None:
    """Locate the lexicographically newest valid run directory matching `exp_id`."""
    pat = re.compile(rf"^{re.escape(exp_id)}(?:_\d{{8}}_\d{{6}}.*)?$")
    roots = search_roots if search_roots is not None else [repo_root]
    for root in roots:
        if not root.is_dir():
            continue
        candidates = sorted(
            [d for d in root.iterdir() if d.is_dir() and pat.match(d.name)],
            key=lambda p: p.name,
            reverse=True,
        )
        for dp in candidates:
            if _is_valid_run_dir(
                dp,
                require_ckpt=require_ckpt,
                subdir=subdir,
                require_ae_ckpt=require_ae_ckpt,
            ):
                return dp
    return None


def _is_valid_run_dir(
    dp: Path,
    require_ckpt: bool = False,
    subdir: str | None = None,
    require_ae_ckpt: bool = False,
) -> bool:
    """Check whether `dp` contains required metrics/checkpoint artifacts."""
    if not dp.is_dir():
        return False

    if subdir:
        target = dp / subdir
        if require_ae_ckpt:
            return (target / "checkpoints" / "ae_model.pt").exists()
        if require_ckpt:
            return (target / "checkpoints" / "pred_x_samples.pt").exists()
        return (target / "metrics.json").exists() or (
            target / "checkpoints" / "pred_x_samples.pt"
        ).exists()

    # Check global/ first, then top-level run directory
    for base in (dp / "global", dp):
        if require_ae_ckpt:
            if (base / "checkpoints" / "ae_model.pt").exists():
                return True
        elif require_ckpt:
            if (base / "checkpoints" / "pred_x_samples.pt").exists():
                return True
        else:
            if (base / "metrics.json").exists():
                return True
    return False


def _apply_dotted_override(raw: dict[str, Any], expr: str) -> None:
    """Apply a `key=value` override into the manifest dict.

    Supports:
      - `paths.figures_output_dir=figures/paper_v2`
      - `runs.exp_033_conditional_node_improved=auto`
      - `aliases.flagship_node=exp_033_v2`
      - Shorthand without prefix: if key matches an entry in `paths`, `aliases`,
        or `runs`, updates that section automatically; otherwise inserts into `runs`.
    """
    if "=" not in expr:
        raise ValueError(f"Invalid --set override '{expr}': expected KEY=VALUE format.")
    key, value = expr.split("=", 1)
    key = key.strip()
    value = value.strip()

    if "." in key:
        section, subkey = key.split(".", 1)
        if section not in raw or not isinstance(raw[section], dict):
            raw[section] = {}
        raw[section][subkey] = value
        return

    if key in raw.get("paths", {}):
        raw["paths"][key] = value
    elif key in raw.get("aliases", {}):
        # If value looks like a concrete directory on disk or "auto", swap the target run entry
        # directly; if value matches another key in runs, re-point the alias.
        if value in raw.get("runs", {}):
            raw["aliases"][key] = value
        else:
            target_key = raw["aliases"][key]
            raw.setdefault("runs", {})[target_key] = value
    else:
        raw.setdefault("runs", {})[key] = value


@dataclass
class PaperManifest:
    """Loaded paper reproducibility manifest with deterministic/latest run resolution."""

    manifest_path: Path
    repo_root: Path
    resolve_mode: str
    raw: dict[str, Any]
    overrides: list[str] = field(default_factory=list)

    @classmethod
    def load(
        cls,
        manifest_path: str | Path | None = None,
        overrides: list[str] | None = None,
        resolve_mode: str | None = None,
        repo_root: str | Path | None = None,
    ) -> "PaperManifest":
        root = Path(repo_root).resolve() if repo_root else REPO_ROOT
        mpath = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST_PATH
        if not mpath.is_absolute():
            mpath = (root / mpath).resolve()
        if not mpath.exists():
            raise FileNotFoundError(f"Paper manifest not found: {mpath}")

        with open(mpath, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        raw_copy = copy.deepcopy(raw)
        applied_overrides = list(overrides or [])
        for expr in applied_overrides:
            _apply_dotted_override(raw_copy, expr)

        mode = resolve_mode or str(raw_copy.get("default_resolve_mode", "manifest"))
        if mode not in VALID_RESOLVE_MODES:
            raise ValueError(
                f"Invalid resolve_mode='{mode}'. Must be one of {VALID_RESOLVE_MODES}."
            )

        return cls(
            manifest_path=mpath,
            repo_root=root,
            resolve_mode=mode,
            raw=raw_copy,
            overrides=applied_overrides,
        )

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------
    def get_path(self, key: str, default: str | None = None) -> Path:
        paths = self.raw.get("paths", {})
        val = paths.get(key, default)
        if val is None:
            raise KeyError(f"Path key '{key}' not found in {self.manifest_path}")
        p = Path(val)
        return p if p.is_absolute() else (self.repo_root / p)

    def get_rel_path(self, key: str, default: str | None = None) -> str:
        p = self.get_path(key, default=default)
        try:
            return str(p.relative_to(self.repo_root))
        except ValueError:  # NO-SILENT-FALLBACK-EXEMPT: path outside repo_root falls back to absolute string representation
            return str(p)

    # ------------------------------------------------------------------
    # Run resolution helpers
    # ------------------------------------------------------------------
    def canonical_run_key(self, key: str) -> str:
        aliases = self.raw.get("aliases", {})
        seen: set[str] = set()
        cur = key
        while cur in aliases and cur not in seen:
            seen.add(cur)
            cur = str(aliases[cur])
        return cur

    def resolve_run(
        self,
        key: str,
        require_ckpt: bool = False,
        subdir: str | None = None,
        require_ae_ckpt: bool = False,
    ) -> Path:
        """Resolve a logical alias, `exp_id`, or explicit directory name to a Path."""
        aliases = self.raw.get("aliases", {})
        runs = self.raw.get("runs", {})

        # Direct existing path passthrough (only when `key` is not a configured alias/run key)
        direct = Path(key)
        if direct.is_absolute() and _is_valid_run_dir(
            direct,
            require_ckpt=require_ckpt,
            subdir=subdir,
            require_ae_ckpt=require_ae_ckpt,
        ):
            return direct
        if key not in runs and key not in aliases:
            direct_rel = self.repo_root / key
            if direct_rel.is_dir() and _is_valid_run_dir(
                direct_rel,
                require_ckpt=require_ckpt,
                subdir=subdir,
                require_ae_ckpt=require_ae_ckpt,
            ):
                return direct_rel

        canonical = self.canonical_run_key(key)
        pinned = runs.get(canonical)

        # Determine whether to use pinned value or auto-discover latest
        use_pinned = (
            self.resolve_mode == "manifest"
            and pinned is not None
            and str(pinned).strip().lower() != "auto"
        )

        if use_pinned:
            p = Path(str(pinned))
            cand = p if p.is_absolute() else (self.repo_root / p)
            if _is_valid_run_dir(
                cand,
                require_ckpt=require_ckpt,
                subdir=subdir,
                require_ae_ckpt=require_ae_ckpt,
            ):
                return cand
            raise FileNotFoundError(
                f"Pinned run for '{key}' (canonical='{canonical}') is missing or incomplete: "
                f"{cand} (require_ckpt={require_ckpt}, subdir={subdir}, require_ae_ckpt={require_ae_ckpt}). "
                f"Update {self.manifest_path} or pass --resolve-mode latest."
            )

        # Auto-discover latest matching run on disk.
        # Search inside `<manifest_dir>/runs` first (for isolated v1/v2 manifests)
        # before falling back to repo_root so v1 and v2 manifests never cross-leak.
        manifest_runs_dir = self.manifest_path.parent / "runs"
        search_roots = [manifest_runs_dir] if manifest_runs_dir.is_dir() else [self.repo_root]
        found = _find_latest_run_on_disk(
            canonical,
            self.repo_root,
            require_ckpt=require_ckpt,
            subdir=subdir,
            require_ae_ckpt=require_ae_ckpt,
            search_roots=search_roots,
        )
        if found is not None:
            return found

        if pinned and str(pinned).strip().lower() != "auto":
            p = Path(str(pinned))
            cand = p if p.is_absolute() else (self.repo_root / p)
            if _is_valid_run_dir(
                cand,
                require_ckpt=require_ckpt,
                subdir=subdir,
                require_ae_ckpt=require_ae_ckpt,
            ):
                return cand

        nearby = sorted(
            d.name for d in self.repo_root.iterdir()
            if d.is_dir() and d.name.startswith(canonical[:12])
        )[:5]
        raise FileNotFoundError(
            f"Could not resolve valid run directory for '{key}' (canonical='{canonical}', "
            f"mode='{self.resolve_mode}', require_ckpt={require_ckpt}, subdir={subdir}). "
            f"Nearby directories: {nearby}"
        )

    def resolve_run_name(
        self,
        key: str,
        require_ckpt: bool = False,
        subdir: str | None = None,
        require_ae_ckpt: bool = False,
    ) -> str:
        """Return run directory path relative to `repo_root` (or absolute string if outside)."""
        p = self.resolve_run(
            key,
            require_ckpt=require_ckpt,
            subdir=subdir,
            require_ae_ckpt=require_ae_ckpt,
        )
        try:
            return str(p.relative_to(self.repo_root))
        except ValueError:  # NO-SILENT-FALLBACK-EXEMPT: path outside repo_root falls back to absolute string representation
            return str(p)

    def resolve_metrics_path(
        self,
        key: str,
        subdir: str | None = None,
    ) -> tuple[Path, Path] | None:
        """Return `(run_dir, metrics_json_path)` or None if no valid run exists."""
        try:
            dp = self.resolve_run(key, require_ckpt=False, subdir=subdir)
        except FileNotFoundError:  # NO-SILENT-FALLBACK-EXEMPT: resolve_metrics_path explicitly returns None when run is absent
            return None
        if subdir and (dp / subdir / "metrics.json").exists():
            return dp, dp / subdir / "metrics.json"
        if (dp / "global" / "metrics.json").exists():
            return dp, dp / "global" / "metrics.json"
        if (dp / "metrics.json").exists():
            return dp, dp / "metrics.json"
        return None

    def resolve_registry(
        self,
        registry_name: str,
        require_ckpt: bool = False,
        subdir: str | None = None,
    ) -> list[tuple[str, str]]:
        """Resolve an ordered list under `registries.<registry_name>` to `(label_or_key, run_dir_name)`."""
        regs = self.raw.get("registries", {})
        if registry_name not in regs:
            raise KeyError(
                f"Registry '{registry_name}' not found in {self.manifest_path}. "
                f"Available: {sorted(regs.keys())}"
            )
        out: list[tuple[str, str]] = []
        for item in regs[registry_name]:
            label = str(item.get("label") or item.get("key"))
            run_key = str(item["run_key"])
            out.append(
                (
                    label,
                    self.resolve_run_name(
                        run_key,
                        require_ckpt=require_ckpt,
                        subdir=subdir,
                    ),
                )
            )
        return out

    # ------------------------------------------------------------------
    # Preflight validation & provenance snapshot
    # ------------------------------------------------------------------
    def validate_all(self) -> dict[str, Any]:
        """Audit every path and every configured run entry in the manifest."""
        missing_inputs: list[dict[str, str]] = []
        for pkey in ("h5ad", "kegg_pathways", "plasticity_markers"):
            p = self.get_path(pkey)
            if not p.exists():
                missing_inputs.append({"key": pkey, "path": str(p)})

        resolved_runs: dict[str, str] = {}
        missing_runs: list[dict[str, str]] = []
        for run_key in sorted(self.raw.get("runs", {}).keys()):
            try:
                resolved_runs[run_key] = self.resolve_run_name(run_key)
            except FileNotFoundError as exc:  # NO-SILENT-FALLBACK-EXEMPT: validate_all records missing runs in structured report
                missing_runs.append({"key": run_key, "error": str(exc)})

        return {
            "ok": (len(missing_inputs) == 0 and len(missing_runs) == 0),
            "manifest_path": str(self.manifest_path),
            "resolve_mode": self.resolve_mode,
            "overrides": list(self.overrides),
            "n_runs_configured": len(self.raw.get("runs", {})),
            "n_runs_resolved": len(resolved_runs),
            "missing_inputs": missing_inputs,
            "missing_runs": missing_runs,
            "resolved_runs": resolved_runs,
        }

    def to_resolved_dict(self) -> dict[str, Any]:
        """Return a serializable snapshot of active paths and resolved run directories."""
        report = self.validate_all()
        return {
            "manifest_path": str(self.manifest_path),
            "manifest_version": self.raw.get("manifest_version"),
            "resolve_mode": self.resolve_mode,
            "overrides": list(self.overrides),
            "paths": {k: str(self.get_path(k)) for k in sorted(self.raw.get("paths", {}).keys())},
            "aliases": dict(self.raw.get("aliases", {})),
            "resolved_runs": report["resolved_runs"],
        }


# ----------------------------------------------------------------------
# Shared argparse helper for consistent CLI flags across all scripts
# ----------------------------------------------------------------------
def add_manifest_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standard `--manifest`, `--resolve-mode`, and `--set` CLI flags."""
    grp = parser.add_argument_group("Paper Manifest & Run-Swapping Options")
    grp.add_argument(
        "--manifest",
        type=str,
        default=None,
        help=(
            "Path to paper_manifest.yaml (default: v2/paper_manifest.yaml). "
            "Clone & edit to run an isolated comparison without touching existing outputs."
        ),
    )
    grp.add_argument(
        "--resolve-mode",
        choices=list(VALID_RESOLVE_MODES),
        default=None,
        help=(
            "'manifest' uses pinned run directories (entries='auto' pick latest); "
            "'latest' ignores pinned timestamps and picks the newest valid run on disk for every experiment."
        ),
    )
    grp.add_argument(
        "--set",
        dest="manifest_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Repeatable ad-hoc manifest override, e.g. "
            "--set flagship_node=<NEW_RUN_DIR> or "
            "--set paths.figures_output_dir=figures/paper_v2."
        ),
    )
    return parser


def load_manifest_from_args(args: argparse.Namespace) -> PaperManifest:
    """Construct a PaperManifest from parsed CLI arguments."""
    return PaperManifest.load(
        manifest_path=getattr(args, "manifest", None),
        overrides=getattr(args, "manifest_overrides", None) or [],
        resolve_mode=getattr(args, "resolve_mode", None),
    )
