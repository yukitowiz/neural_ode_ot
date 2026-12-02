#!/usr/bin/env python3
"""
Simple experiment comparison utility.

This script compares experiment runs created by the lightweight runner.
Each run directory is expected to contain at least a `metrics.json` file.
Optionally it may contain `sindy_equations.txt` (or per-cluster sindy files)
which this script can diff.

Usage examples:
  python neural_ode_ot/experiments/tools/compare_experiments.py runs/exp_001_*/ runs/exp_002_* \
      --pairs exp_001_20260414_120000 exp_002_20260414_121000

  python neural_ode_ot/experiments/tools/compare_experiments.py \
      experiments/runs/exp_001_* experiments/runs/exp_002_* --output summary.csv

Features:
 - Loads metrics.json from each provided run directory.
 - Prints a table of metrics across runs (union of keys).
 - Optionally writes CSV summary (--output).
 - Optionally diffs SINDy equation text files between two runs (--diff pair).
 - Compares metric differences for specified pairs (--pairs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import glob
import csv
import difflib
from typing import Dict, List, Optional, Tuple


def find_run_dirs(inputs: List[str]) -> List[str]:
    """Expand globs and validate directories."""
    out = []
    for pat in inputs:
        matches = glob.glob(pat)
        if not matches:
            # If direct path exists, add it
            if os.path.isdir(pat):
                out.append(pat)
            else:
                print(f"Warning: pattern '{pat}' did not match any run directories.", file=sys.stderr)
        else:
            for m in sorted(matches):
                if os.path.isdir(m):
                    out.append(m)
    # remove duplicates preserving order
    seen = set()
    uniq = []
    for d in out:
        if d not in seen:
            seen.add(d)
            uniq.append(d)
    return uniq


def load_metrics_from_run(run_dir: str) -> Optional[Dict]:
    """Load metrics.json from run_dir if exists."""
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(metrics_path):
        # try alternative location
        candidates = [p for p in glob.glob(os.path.join(run_dir, "*metrics*.json"))]
        if candidates:
            metrics_path = candidates[0]
        else:
            return None
    try:
        with open(metrics_path, "r") as fh:
            data = json.load(fh)
        return data
    except Exception as e:
        print(f"Failed to read metrics from {metrics_path}: {e}", file=sys.stderr)
        return None


def aggregate_metrics(run_dirs: List[str]) -> Tuple[List[str], List[str], Dict[str, Dict[str, object]]]:
    """
    Returns (runs, sorted_metric_keys, metrics_map)
    metrics_map: run_dir -> {metric_key: value}
    """
    metrics_map = {}
    keys = set()
    for d in run_dirs:
        m = load_metrics_from_run(d)
        if m is None:
            print(f"Warning: no metrics.json in {d}", file=sys.stderr)
            m = {}
        metrics_map[d] = m
        keys.update(m.keys())
    sorted_keys = sorted(keys)
    runs = list(run_dirs)
    return runs, sorted_keys, metrics_map


def print_metrics_table(runs: List[str], keys: List[str], metrics_map: Dict[str, Dict[str, object]]):
    """Pretty-print a table to stdout with runs as columns and metrics as rows."""
    # header
    run_names = [os.path.basename(r.rstrip("/")) for r in runs]
    col_width = max(12, max((len(n) for n in run_names), default=12))
    # compute widths
    key_width = max(20, max((len(k) for k in keys), default=20))
    # print header
    header = f"{'metric'.ljust(key_width)}"
    for rn in run_names:
        header += " | " + rn.ljust(col_width)
    print(header)
    print("-" * len(header))
    for k in keys:
        row = k.ljust(key_width)
        for r in runs:
            v = metrics_map.get(r, {}).get(k, "")
            # format numbers succinctly
            if isinstance(v, float):
                cell = f"{v:.6g}"
            else:
                cell = str(v)
            row += " | " + cell.ljust(col_width)
        print(row)


def write_csv_summary(output_path: str, runs: List[str], keys: List[str], metrics_map: Dict[str, Dict[str, object]]):
    """Write a CSV where columns are: metric, run1, run2, ..."""
    run_names = [os.path.basename(r.rstrip("/")) for r in runs]
    with open(output_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric"] + run_names)
        for k in keys:
            row = [k]
            for r in runs:
                v = metrics_map.get(r, {}).get(k, "")
                row.append(v)
            writer.writerow(row)
    print(f"Wrote CSV summary to: {output_path}")


def diff_text_files(a_path: str, b_path: str, n_lines: int = 400) -> str:
    """Return a unified diff of two text files (string)."""
    try:
        with open(a_path, "r", errors="ignore") as fa:
            a_lines = fa.readlines()
    except Exception as exc:
        print(f"[STATUS: DEGRADED] Failed to read {a_path}: {exc}", file=sys.stderr)
        a_lines = [f"(failed to read {a_path})\n"]
    try:
        with open(b_path, "r", errors="ignore") as fb:
            b_lines = fb.readlines()
    except Exception as exc:
        print(f"[STATUS: DEGRADED] Failed to read {b_path}: {exc}", file=sys.stderr)
        b_lines = [f"(failed to read {b_path})\n"]
    diff = difflib.unified_diff(a_lines, b_lines, fromfile=a_path, tofile=b_path, n=n_lines)
    return "".join(diff)


def find_sindy_file(run_dir: str) -> Optional[str]:
    """
    Locate a SINDy equations file. Prefer 'sindy_equations.txt', otherwise any file
    containing 'sindy' and 'equation' or 'equations' in name.
    """
    candidates = []
    p1 = os.path.join(run_dir, "sindy_equations.txt")
    if os.path.exists(p1):
        return p1
    # search for files with 'sindy' in name
    for fn in os.listdir(run_dir):
        lfn = fn.lower()
        if "sindy" in lfn:
            candidates.append(os.path.join(run_dir, fn))
    if candidates:
        return sorted(candidates)[0]
    return None


def compare_pair_metrics(a: str, b: str, metrics_map: Dict[str, Dict[str, object]], keys: List[str]):
    """Print differences for two runs: value_b - value_a for numeric metrics."""
    print(f"\nComparing metrics: {os.path.basename(a)}  <--  {os.path.basename(b)}")
    print("-" * 60)
    any_printed = False
    for k in keys:
        va = metrics_map.get(a, {}).get(k, None)
        vb = metrics_map.get(b, {}).get(k, None)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            diff = vb - va
            print(f"{k}: {va} -> {vb} (Δ = {diff:.6g})")
            any_printed = True
        else:
            if va != vb:
                print(f"{k}: {va} -> {vb}")
                any_printed = True
    if not any_printed:
        print("No differences detected (or metrics not numeric / missing).")


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Compare experiment runs' metrics and SINDy outputs.")
    p.add_argument("runs", nargs="+", help="Run directories (supports glob patterns). Example: experiments/runs/exp_*")
    p.add_argument("--output", "-o", type=str, default=None, help="Optional CSV file to write summary.")
    p.add_argument("--pairs", "-p", nargs="+", default=None,
                   help="Specify run basenames to compare pairwise. Provide two names (a b) or multiple pairs in sequence.")
    p.add_argument("--diff", action="store_true", help="If set, attempt to diff SINDy equation text between first two runs.")
    p.add_argument("--diff-file", type=str, default=None,
                   help="Specify a particular file name (relative to run dir) to diff (e.g. 'sindy_equations.txt').")
    args = p.parse_args(argv)

    run_dirs = find_run_dirs(args.runs)
    if not run_dirs:
        print("No run directories found. Exiting.", file=sys.stderr)
        sys.exit(1)

    runs, keys, metrics_map = aggregate_metrics(run_dirs)

    print("\nAggregated metrics across runs:")
    print_metrics_table(runs, keys, metrics_map)

    if args.output:
        write_csv_summary(args.output, runs, keys, metrics_map)

    # compare specified pairs; --pairs expects basenames or full run dir names
    if args.pairs:
        # expand names to full run dirs
        # If only two provided, compare them
        pair_names = args.pairs
        if len(pair_names) == 2:
            # try to match to run dirs
            a_candidates = [r for r in runs if os.path.basename(r).startswith(pair_names[0]) or os.path.basename(r) == pair_names[0]]
            b_candidates = [r for r in runs if os.path.basename(r).startswith(pair_names[1]) or os.path.basename(r) == pair_names[1]]
            if not a_candidates or not b_candidates:
                print("Could not resolve pair names to run directories. Please provide full run dir names or unique prefixes.", file=sys.stderr)
            else:
                a = a_candidates[-1]
                b = b_candidates[-1]
                compare_pair_metrics(a, b, metrics_map, keys)
        else:
            print("Please provide exactly two run identifiers to compare with --pairs A B", file=sys.stderr)

    # diff SINDy files between first two runs if requested
    if args.diff:
        if len(runs) < 2:
            print("Need at least two runs to diff SINDy outputs.", file=sys.stderr)
        else:
            a = runs[0]
            b = runs[1]
            if args.diff_file:
                fa = os.path.join(a, args.diff_file)
                fb = os.path.join(b, args.diff_file)
                if not os.path.exists(fa) or not os.path.exists(fb):
                    print(f"One of the specified diff files does not exist: {fa}, {fb}", file=sys.stderr)
                else:
                    diff = diff_text_files(fa, fb)
                    print("\n=== Unified diff of specified file ===\n")
                    print(diff if diff else "(no differences)")
            else:
                fa = find_sindy_file(a)
                fb = find_sindy_file(b)
                if fa and fb:
                    print(f"Diffing SINDy files:\n  {fa}\n  {fb}\n")
                    diff = diff_text_files(fa, fb)
                    if not diff:
                        print("(no differences)")
                    else:
                        print(diff)
                else:
                    print("Could not find sindy_equations files in the first two runs.", file=sys.stderr)


if __name__ == "__main__":
    main()
