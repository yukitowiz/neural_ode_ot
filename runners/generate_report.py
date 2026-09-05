import os
import sys
import glob
import json
import yaml
import argparse
import pandas as pd
import requests
import ast

def fetch_gene_summary(gene_symbol):
    """Fetch official NCBI RefSeq summary from MyGene.info API."""
    try:
        url = f"https://mygene.info/v3/query?q=symbol:{gene_symbol}&fields=summary&species=human"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data.get("hits") and len(data["hits"]) > 0:
                summary = data["hits"][0].get("summary", "")
                if summary:
                    return summary
        return "No summary available in external database."
    except Exception as e:
        return f"Error fetching data: {str(e)}"

def extract_config_differences(yaml_files):
    # Load all configs and find differing keys
    configs = {}
    for yf in yaml_files:
        with open(yf, 'r') as f:
            configs[yf] = yaml.safe_load(f)
    
    key_params = [
        ("OT Unbalanced", lambda c: c.get('ot', {}).get('unbalanced', False)),
        ("Trapping Enabled", lambda c: c.get('sindy', {}).get('trapping_enabled', False)),
        ("Covariance Loss", lambda c: c.get('ae', {}).get('use_covariance_loss', False)),
        ("SINDy Method", lambda c: c.get('sindy', {}).get('differentiation_method', 'FiniteDifference'))
    ]
    
    results = {}
    for yf, cfg in configs.items():
        exp_name = os.path.basename(os.path.dirname(yf))
        results[exp_name] = {name: func(cfg) for name, func in key_params}
    return results

def get_region_subdirs(d):
    subdirs = [os.path.join(d, s) for s in os.listdir(d) if os.path.isdir(os.path.join(d, s)) and os.path.exists(os.path.join(d, s, "checkpoints"))]
    if not subdirs and os.path.exists(os.path.join(d, "checkpoints")):
        return [d]
    return subdirs

def generate_report(directories, output_file="model_comparison_report.md"):
    report_lines = []
    report_lines.append("# Automated Model Evaluation & Deep-Dive Report\n")
    
    # 1. Model Comparison
    report_lines.append("## 📊 Model Comparison\n")
    report_lines.append("| Experiment | Region | EMD (Dist Fidelity) | Smoothness | SINDy Clusters | OT Unbalanced | Trapping | Covariance Loss | SINDy Method |")
    report_lines.append("|---|---|---|---|---|---|---|---|---|")
    
    for d in directories:
        exp_name = os.path.basename(d.rstrip('/'))
        
        exp_prefix = exp_name.split('_2026')[0]
        yaml_files = glob.glob(os.path.join("experiments", "configs", f"{exp_prefix}*.yaml"))
        unbal = trap = cov = sm = "N/A"
        if yaml_files:
            with open(yaml_files[0], 'r') as f:
                cfg = yaml.safe_load(f)
                unbal = str(cfg.get('ot', {}).get('unbalanced', False))
                trap = str(cfg.get('sindy', {}).get('trapping_enabled', False))
                cov = str(cfg.get('ae', {}).get('use_covariance_loss', False))
                sm = str(cfg.get('sindy', {}).get('differentiation_method', 'FiniteDifference'))
                
        region_dirs = get_region_subdirs(d)
        
        for rdir in region_dirs:
            region_name = os.path.basename(rdir) if rdir != d else "global"
            
            metrics_file = os.path.join(rdir, "metrics.json")
            emd = smoothness = "N/A"
            if os.path.exists(metrics_file):
                with open(metrics_file, "r") as f:
                    m = json.load(f)
                    emd = f"{m.get('emd', 0):.4f}"
                    smoothness = f"{m.get('smoothness', 0):.4f}"
                    
            summary_csv = os.path.join(rdir, "downstream_analysis", "cluster_annotations_summary.csv")
            num_clusters = "N/A"
            if os.path.exists(summary_csv):
                df = pd.read_csv(summary_csv)
                num_clusters = str(len(df))
                
            report_lines.append(f"| {exp_name} | {region_name} | {emd} | {smoothness} | {num_clusters} | {unbal} | {trap} | {cov} | {sm} |")
        
    report_lines.append("\n")
    
    # 2. Deep-Dive Results
    report_lines.append("## 🧬 Specific Cluster Deep-Dive (Plasticity Markers)\n")
    
    for d in directories:
        exp_name = os.path.basename(d.rstrip('/'))
        region_dirs = get_region_subdirs(d)
        
        for rdir in region_dirs:
            region_name = os.path.basename(rdir) if rdir != d else "global"
            summary_csv = os.path.join(rdir, "downstream_analysis", "cluster_annotations_summary.csv")
            if not os.path.exists(summary_csv):
                continue
                
            df = pd.read_csv(summary_csv)
            has_markers = df[df['Plasticity_Markers'] != "[]"].copy()
            
            if has_markers.empty:
                continue
                
            report_lines.append(f"### Experiment: {exp_name} (Region: {region_name})\n")
            
            for _, row in has_markers.iterrows():
                markers_str = row['Plasticity_Markers']
                try:
                    markers = ast.literal_eval(markers_str)
                except:
                    markers = [markers_str]
                    
                term = row['Top_GO_Term']
                cid = row['Cluster']
                size = row['Size']
                
                insights = []
                for m in markers:
                    gene_summary = fetch_gene_summary(m)
                    insights.append(f"**{m}**: {gene_summary}")
                    
                insight_text = "<br>".join(insights)
                
                report_lines.append(f"* **Cluster {cid} ({', '.join(markers)} を含む, {size}遺伝子)**")
                report_lines.append(f"  * **主要機能 (GO)**: `{term}`")
                report_lines.append(f"  * **データベース情報 (NCBI RefSeq)**:<br>{insight_text}\n")
        
    with open(output_file, "w") as f:
        f.write("\n".join(report_lines))
        
    print(f"Report generated successfully: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", nargs='+', required=True, help="List of experiment result directories")
    parser.add_argument("--output", type=str, default="model_comparison_report.md")
    args = parser.parse_args()
    generate_report(args.dirs, args.output)
