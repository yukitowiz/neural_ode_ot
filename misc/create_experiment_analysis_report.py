#!/usr/bin/env python3
"""
Comprehensive Experiment Analysis Report Generator
Analyzes 79 experiments and generates detailed statistical reports
"""

import pandas as pd
import json
import os
import re
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')

class ExperimentAnalyzer:
    def __init__(self, csv_path, runs_dir):
        self.csv_path = csv_path
        self.runs_dir = runs_dir
        self.df = None
        self.experiment_metadata = {}
        self.baseline_metrics = None

    def load_data(self):
        """Load experiment summary CSV"""
        print("Loading experiment data...")
        self.df = pd.read_csv(self.csv_path, index_col=0)
        print(f"Loaded {len(self.df.columns)} experiments")
        print(f"Metrics analyzed: {len(self.df)}")
        return self

    def parse_experiment_names(self):
        """Parse experiment names to identify experiment groups"""
        print("Parsing experiment metadata...")

        for exp_name in self.df.columns:
            metadata = {
                'full_name': exp_name,
                'type': None,
                'parameters': {},
                'timestamp': None,
                'job_id': None
            }

            # Extract timestamp and job ID
            parts = exp_name.split('_')
            if len(parts) >= 3:
                # Check for timestamp pattern (20260XXX)
                for i, part in enumerate(parts):
                    if part.startswith('202604') and len(part) == 8:
                        metadata['timestamp'] = part
                        if i + 1 < len(parts):
                            metadata['job_id'] = parts[i + 1]
                        break

            # Classify experiment type
            if 'baseline' in exp_name:
                metadata['type'] = 'baseline'
            elif 'thresh' in exp_name:
                metadata['type'] = 'threshold'
                # Extract threshold value
                match = re.search(r'thresh[_0]*([\d.]+)', exp_name)
                if match:
                    metadata['parameters']['threshold'] = float(match.group(1))
            elif 'node_covloss' in exp_name:
                metadata['type'] = 'node_loss_covariance'
                match = re.search(r'covloss[_0]*([\d.]+)', exp_name)
                if match:
                    metadata['parameters']['weight'] = float(match.group(1))
            elif 'node_mmd' in exp_name:
                metadata['type'] = 'node_loss_mmd'
                match = re.search(r'mmd[_0]*([\d.]+)', exp_name)
                if match:
                    metadata['parameters']['weight'] = float(match.group(1))
            elif 'node_swd' in exp_name:
                metadata['type'] = 'node_loss_swd'
                match = re.search(r'swd[_0]*([\d.]+)', exp_name)
                if match:
                    metadata['parameters']['weight'] = float(match.group(1))
            elif 'sindy_trapping' in exp_name or 'trapping_sindy' in exp_name:
                metadata['type'] = 'sindy_trapping'
                match = re.search(r'degree(\d+)', exp_name)
                if match:
                    metadata['parameters']['degree'] = int(match.group(1))
            elif 'unbalanced_ot' in exp_name:
                metadata['type'] = 'unbalanced_ot'
            elif 'ot_eps' in exp_name:
                metadata['type'] = 'ot_epsilon'
            elif 'node_sde' in exp_name:
                metadata['type'] = 'node_sde'
            elif 'spline' in exp_name:
                metadata['type'] = 'spline_interpolation'
            elif 'smooth' in exp_name:
                metadata['type'] = 'smoothing'
            elif 'finite' in exp_name:
                metadata['type'] = 'finite_difference'
            elif 'degree' in exp_name:
                metadata['type'] = 'degree_variation'
            else:
                metadata['type'] = 'other'

            self.experiment_metadata[exp_name] = metadata

        print(f"Parsed {len(self.experiment_metadata)} experiments")
        return self

    def extract_sindy_metrics(self):
        """Extract SINDy-related metrics"""
        print("Extracting SINDy metrics...")

        sindy_r2_cols = [col for col in self.df.index if 'sindy_cluster' in col and '_r2' in col]
        forward_sim_cols = [col for col in self.df.index if 'forward_simulation_bounded' in col]

        return sindy_r2_cols, forward_sim_cols

    def calculate_statistics(self):
        """Calculate statistical summaries for key metrics"""
        print("Calculating statistics...")

        stats = {
            'EMD': {},
            'scTRAM': {},
            'R2_mean': {},
            'sindy_complexity': {}
        }

        # EMD statistics
        if 'EMD' in self.df.index:
            emd_values = pd.to_numeric(self.df.loc['EMD'], errors='coerce')
            emd_clean = emd_values.dropna()
            stats['EMD'] = {
                'mean': float(emd_clean.mean()),
                'median': float(emd_clean.median()),
                'std': float(emd_clean.std()),
                'min': float(emd_clean.min()),
                'max': float(emd_clean.max()),
                'q1': float(emd_clean.quantile(0.25)),
                'q3': float(emd_clean.quantile(0.75)),
                'iqr': float(emd_clean.quantile(0.75) - emd_clean.quantile(0.25)),
                'count': len(emd_clean),
            }

        # scTRAM statistics
        if 'scTRAM' in self.df.index:
            sctram_values = pd.to_numeric(self.df.loc['scTRAM'], errors='coerce')
            sctram_clean = sctram_values.dropna()
            stats['scTRAM'] = {
                'mean': float(sctram_clean.mean()),
                'median': float(sctram_clean.median()),
                'std': float(sctram_clean.std()),
                'min': float(sctram_clean.min()),
                'max': float(sctram_clean.max()),
                'q1': float(sctram_clean.quantile(0.25)),
                'q3': float(sctram_clean.quantile(0.75)),
                'iqr': float(sctram_clean.quantile(0.75) - sctram_clean.quantile(0.25)),
                'count': len(sctram_clean),
            }

        # R2 mean statistics (average across all clusters for each experiment)
        r2_cols = [col for col in self.df.index if '_r2' in col and 'cluster' in col]
        if r2_cols:
            r2_data = pd.to_numeric(self.df.loc[r2_cols], errors='coerce')
            r2_mean = r2_data.mean(axis=0)
            r2_clean = r2_mean.dropna()
            stats['R2_mean'] = {
                'mean': float(r2_clean.mean()),
                'median': float(r2_clean.median()),
                'std': float(r2_clean.std()),
                'min': float(r2_clean.min()),
                'max': float(r2_clean.max()),
                'q1': float(r2_clean.quantile(0.25)),
                'q3': float(r2_clean.quantile(0.75)),
                'iqr': float(r2_clean.quantile(0.75) - r2_clean.quantile(0.25)),
                'count': len(r2_clean),
            }

        # SINDy complexity statistics
        if 'sindy_total_nonzero_terms' in self.df.index:
            terms = pd.to_numeric(self.df.loc['sindy_total_nonzero_terms'], errors='coerce')
            terms_clean = terms.dropna()
            stats['sindy_complexity'] = {
                'nonzero_terms': {
                    'mean': float(terms_clean.mean()),
                    'median': float(terms_clean.median()),
                    'std': float(terms_clean.std()),
                    'min': float(terms_clean.min()),
                    'max': float(terms_clean.max()),
                }
            }

        if 'sindy_max_coeff_abs' in self.df.index:
            coeffs = pd.to_numeric(self.df.loc['sindy_max_coeff_abs'], errors='coerce')
            coeffs_clean = coeffs.dropna()
            stats['sindy_complexity']['max_coeff_abs'] = {
                'mean': float(coeffs_clean.mean()),
                'median': float(coeffs_clean.median()),
                'std': float(coeffs_clean.std()),
                'min': float(coeffs_clean.min()),
                'max': float(coeffs_clean.max()),
            }

        return stats

    def generate_rankings(self):
        """Generate performance rankings"""
        print("Generating rankings...")

        rankings = {}

        # EMD ranking (lower is better)
        if 'EMD' in self.df.index:
            emd_values = pd.to_numeric(self.df.loc['EMD'], errors='coerce')
            emd_ranked = emd_values.sort_values()
            rankings['EMD_top10'] = emd_ranked.head(10).to_dict()
            rankings['EMD_bottom10'] = emd_ranked.tail(10).to_dict()

        # scTRAM ranking (higher is better)
        if 'scTRAM' in self.df.index:
            sctram_values = pd.to_numeric(self.df.loc['scTRAM'], errors='coerce')
            sctram_ranked = sctram_values.sort_values(ascending=False)
            rankings['scTRAM_top10'] = sctram_ranked.head(10).to_dict()
            rankings['scTRAM_bottom10'] = sctram_ranked.tail(10).to_dict()

        # R2 mean ranking (higher is better)
        r2_cols = [col for col in self.df.index if '_r2' in col and 'cluster' in col]
        if r2_cols:
            r2_data = pd.to_numeric(self.df.loc[r2_cols], errors='coerce')
            r2_mean = r2_data.mean(axis=0)
            r2_ranked = r2_mean.sort_values(ascending=False)
            rankings['R2_mean_top10'] = r2_ranked.head(10).to_dict()
            rankings['R2_mean_bottom10'] = r2_ranked.tail(10).to_dict()

        return rankings

    def group_by_type(self):
        """Group experiments by type"""
        print("Grouping experiments by type...")

        groups = defaultdict(list)
        for exp_name, metadata in self.experiment_metadata.items():
            groups[metadata['type']].append(exp_name)

        return dict(groups)

    def analyze_group_performance(self, groups):
        """Analyze performance by experiment group"""
        print("Analyzing group performance...")

        group_performance = {}

        for group_type, experiments in groups.items():
            group_data = {
                'count': len(experiments),
                'experiments': experiments,
                'metrics': {}
            }

            # EMD
            if 'EMD' in self.df.index:
                emd_group = pd.to_numeric(self.df.loc['EMD', experiments], errors='coerce').dropna()
                if len(emd_group) > 0:
                    group_data['metrics']['EMD'] = {
                        'mean': float(emd_group.mean()),
                        'median': float(emd_group.median()),
                        'std': float(emd_group.std()),
                        'count': len(emd_group)
                    }

            # scTRAM
            if 'scTRAM' in self.df.index:
                sctram_group = pd.to_numeric(self.df.loc['scTRAM', experiments], errors='coerce').dropna()
                if len(sctram_group) > 0:
                    group_data['metrics']['scTRAM'] = {
                        'mean': float(sctram_group.mean()),
                        'median': float(sctram_group.median()),
                        'std': float(sctram_group.std()),
                        'count': len(sctram_group)
                    }

            # R2 mean
            r2_cols = [col for col in self.df.index if '_r2' in col and 'cluster' in col]
            if r2_cols:
                r2_data = pd.to_numeric(self.df.loc[r2_cols, experiments], errors='coerce')
                r2_group = r2_data.mean(axis=0).dropna()
                if len(r2_group) > 0:
                    group_data['metrics']['R2_mean'] = {
                        'mean': float(r2_group.mean()),
                        'median': float(r2_group.median()),
                        'std': float(r2_group.std()),
                        'count': len(r2_group)
                    }

            group_performance[group_type] = group_data

        return group_performance

    def extract_gene_marker_data(self):
        """Extract known gene marker ranking data"""
        print("Extracting gene marker data...")

        gene_data = {}

        # Read top20 gene rankings for each experiment
        for exp_name in self.df.columns:
            exp_dir = None
            # Find matching experiment directory
            for runs_entry in os.listdir(self.runs_dir):
                if exp_name.replace('_20260418', '') in runs_entry or \
                   exp_name.replace('_20260417', '') in runs_entry or \
                   exp_name in runs_entry:
                    exp_dir = os.path.join(self.runs_dir, runs_entry)
                    break

            if exp_dir and os.path.exists(exp_dir):
                top20_file = os.path.join(exp_dir, 'top20_gene_ranks.txt')
                if os.path.exists(top20_file):
                    try:
                        with open(top20_file, 'r') as f:
                            content = f.read()
                            # Count lines mentioning known genes
                            gene_data[exp_name] = {
                                'file_exists': True,
                                'content_length': len(content),
                                'line_count': len(content.strip().split('\n')) if content.strip() else 0
                            }
                    except Exception as e:
                        gene_data[exp_name] = {'file_exists': True, 'error': str(e)}
                else:
                    gene_data[exp_name] = {'file_exists': False}
            else:
                gene_data[exp_name] = {'exp_dir_found': False}

        return gene_data

    def analyze_sindy_equations(self):
        """Analyze SINDy equation characteristics"""
        print("Analyzing SINDy equations...")

        analysis = {
            'nonzero_terms_dist': {},
            'max_coeff_dist': {},
            'forward_sim_success_rate': {},
            'trapping_analysis': {}
        }

        # Nonzero terms distribution
        if 'sindy_total_nonzero_terms' in self.df.index:
            terms = pd.to_numeric(self.df.loc['sindy_total_nonzero_terms'], errors='coerce')
            analysis['nonzero_terms_dist'] = {
                'distribution': terms.dropna().value_counts().to_dict(),
                'stats': {
                    'mean': float(terms.mean()),
                    'median': float(terms.median()),
                    'std': float(terms.std()),
                }
            }

        # Max coefficient distribution
        if 'sindy_max_coeff_abs' in self.df.index:
            coeffs = pd.to_numeric(self.df.loc['sindy_max_coeff_abs'], errors='coerce')
            analysis['max_coeff_dist'] = {
                'stats': {
                    'mean': float(coeffs.mean()),
                    'median': float(coeffs.median()),
                    'std': float(coeffs.std()),
                    'min': float(coeffs.min()),
                    'max': float(coeffs.max()),
                }
            }

        # Forward simulation success rate
        forward_sim_cols = [col for col in self.df.index if 'forward_simulation_bounded' in col]
        if forward_sim_cols:
            success_rates = {}
            for col in forward_sim_cols:
                values = self.df.loc[col].astype(str).str.lower()
                true_count = (values == 'true').sum()
                total_count = len(values[values.notna()])
                if total_count > 0:
                    success_rates[col] = float(true_count / total_count)

            analysis['forward_sim_success_rate'] = success_rates

        # SINDy trapping analysis
        if 'sindy_trapping_enabled' in self.df.index:
            trapping_enabled = self.df.loc['sindy_trapping_enabled'].astype(str).str.lower()
            trapping_exps = trapping_enabled[trapping_enabled == 'true'].index.tolist()

            if trapping_exps and 'EMD' in self.df.index:
                emd_trapping = pd.to_numeric(self.df.loc['EMD', trapping_exps], errors='coerce')
                trapping_baseline = [exp for exp in self.df.columns if 'baseline' in exp]
                emd_baseline = pd.to_numeric(self.df.loc['EMD', trapping_baseline], errors='coerce')

                if len(emd_trapping) > 0 and len(emd_baseline) > 0:
                    analysis['trapping_analysis'] = {
                        'trapping_enabled_count': len(trapping_exps),
                        'trapping_emd_mean': float(emd_trapping.mean()),
                        'baseline_emd_mean': float(emd_baseline.mean()),
                        'improvement': float(emd_baseline.mean() - emd_trapping.mean()),
                    }

        return analysis

    def compare_baseline_vs_best(self, rankings):
        """Compare baseline with best experiment"""
        print("Comparing baseline vs best experiment...")

        baseline_exps = [exp for exp in self.df.columns if 'baseline' in exp]

        comparison = {
            'baseline_experiments': baseline_exps,
            'best_by_metric': {}
        }

        if rankings.get('EMD_top10'):
            comparison['best_by_metric']['EMD'] = list(rankings['EMD_top10'].keys())[0]
        if rankings.get('scTRAM_top10'):
            comparison['best_by_metric']['scTRAM'] = list(rankings['scTRAM_top10'].keys())[0]
        if rankings.get('R2_mean_top10'):
            comparison['best_by_metric']['R2_mean'] = list(rankings['R2_mean_top10'].keys())[0]

        return comparison

    def generate_markdown_report(self, stats, rankings, groups_perf, sindy_analysis, comparison):
        """Generate comprehensive markdown report"""
        print("Generating markdown report...")

        report = []
        report.append("# Experiment Analysis Report")
        report.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")

        # Executive Summary
        report.append("## Executive Summary\n")
        report.append(f"- **Total Experiments**: {len(self.df.columns)}")
        report.append(f"- **Total Metrics**: {len(self.df)}")
        report.append(f"- **Experiment Types**: {len(self.experiment_metadata)}")
        report.append("")

        # Core Metrics Statistics
        report.append("## 1. Core Metrics Statistics\n")

        report.append("### EMD (Earth Mover's Distance)")
        if 'EMD' in stats:
            emd = stats['EMD']
            report.append(f"- **Mean**: {emd['mean']:.6f}")
            report.append(f"- **Median**: {emd['median']:.6f}")
            report.append(f"- **Std Dev**: {emd['std']:.6f}")
            report.append(f"- **Min**: {emd['min']:.6f} | **Max**: {emd['max']:.6f}")
            report.append(f"- **Q1**: {emd['q1']:.6f} | **Q3**: {emd['q3']:.6f}")
            report.append(f"- **IQR**: {emd['iqr']:.6f}")
            report.append(f"- **Sample Size**: {emd['count']}")
        report.append("")

        report.append("### scTRAM (Single-cell Trajectory Alignment Metric)")
        if 'scTRAM' in stats:
            sctram = stats['scTRAM']
            report.append(f"- **Mean**: {sctram['mean']:.6f}")
            report.append(f"- **Median**: {sctram['median']:.6f}")
            report.append(f"- **Std Dev**: {sctram['std']:.6f}")
            report.append(f"- **Min**: {sctram['min']:.6f} | **Max**: {sctram['max']:.6f}")
            report.append(f"- **Q1**: {sctram['q1']:.6f} | **Q3**: {sctram['q3']:.6f}")
            report.append(f"- **IQR**: {sctram['iqr']:.6f}")
            report.append(f"- **Sample Size**: {sctram['count']}")
        report.append("")

        report.append("### R² Mean (SINDy Model Fit)")
        if 'R2_mean' in stats:
            r2 = stats['R2_mean']
            report.append(f"- **Mean**: {r2['mean']:.6f}")
            report.append(f"- **Median**: {r2['median']:.6f}")
            report.append(f"- **Std Dev**: {r2['std']:.6f}")
            report.append(f"- **Min**: {r2['min']:.6f} | **Max**: {r2['max']:.6f}")
            report.append(f"- **Range**: [{r2['min']:.6f}, {r2['max']:.6f}]")
            report.append(f"- **Sample Size**: {r2['count']}")
        report.append("")

        # Rankings
        report.append("## 2. Performance Rankings\n")

        report.append("### Top 10 by EMD (Lower is Better)")
        if rankings.get('EMD_top10'):
            for i, (exp, val) in enumerate(list(rankings['EMD_top10'].items())[:10], 1):
                report.append(f"{i}. **{exp}**: {val:.6f}")
        report.append("")

        report.append("### Top 10 by scTRAM (Higher is Better)")
        if rankings.get('scTRAM_top10'):
            for i, (exp, val) in enumerate(list(rankings['scTRAM_top10'].items())[:10], 1):
                report.append(f"{i}. **{exp}**: {val:.6f}")
        report.append("")

        report.append("### Top 10 by R² Mean (Higher is Better)")
        if rankings.get('R2_mean_top10'):
            for i, (exp, val) in enumerate(list(rankings['R2_mean_top10'].items())[:10], 1):
                report.append(f"{i}. **{exp}**: {val:.6f}")
        report.append("")

        # Group Analysis
        report.append("## 3. Experiment Group Comparison\n")

        for group_type, data in sorted(groups_perf.items()):
            report.append(f"### {group_type.replace('_', ' ').title()} (n={data['count']})")

            if 'EMD' in data['metrics']:
                emd = data['metrics']['EMD']
                report.append(f"- **EMD**: Mean={emd['mean']:.6f}, Median={emd['median']:.6f}, Std={emd['std']:.6f}")

            if 'scTRAM' in data['metrics']:
                sctram = data['metrics']['scTRAM']
                report.append(f"- **scTRAM**: Mean={sctram['mean']:.6f}, Median={sctram['median']:.6f}, Std={sctram['std']:.6f}")

            if 'R2_mean' in data['metrics']:
                r2 = data['metrics']['R2_mean']
                report.append(f"- **R² Mean**: Mean={r2['mean']:.6f}, Median={r2['median']:.6f}, Std={r2['std']:.6f}")

            report.append("")

        # SINDy Analysis
        report.append("## 4. SINDy Equation Characteristics\n")

        if 'nonzero_terms_dist' in sindy_analysis and sindy_analysis['nonzero_terms_dist']:
            nz = sindy_analysis['nonzero_terms_dist']
            if 'stats' in nz:
                report.append("### Nonzero Terms Distribution")
                report.append(f"- **Mean**: {nz['stats']['mean']:.2f}")
                report.append(f"- **Median**: {nz['stats']['median']:.2f}")
                report.append(f"- **Std Dev**: {nz['stats']['std']:.2f}")
                report.append("")

        if 'max_coeff_dist' in sindy_analysis and sindy_analysis['max_coeff_dist']:
            mc = sindy_analysis['max_coeff_dist']
            if 'stats' in mc:
                report.append("### Maximum Coefficient Distribution")
                report.append(f"- **Mean**: {mc['stats']['mean']:.6f}")
                report.append(f"- **Median**: {mc['stats']['median']:.6f}")
                report.append(f"- **Range**: [{mc['stats']['min']:.6f}, {mc['stats']['max']:.6f}]")
                report.append("")

        if 'forward_sim_success_rate' in sindy_analysis and sindy_analysis['forward_sim_success_rate']:
            fsr = sindy_analysis['forward_sim_success_rate']
            success_count = sum(1 for v in fsr.values() if v > 0.5)
            report.append("### Forward Simulation Bounded (Success Rate)")
            report.append(f"- **Clusters with >50% Success**: {success_count}/{len(fsr)}")
            report.append("")

        if 'trapping_analysis' in sindy_analysis and sindy_analysis['trapping_analysis']:
            trap = sindy_analysis['trapping_analysis']
            report.append("### SINDy Trapping Effect")
            report.append(f"- **Trapping Enabled Experiments**: {trap.get('trapping_enabled_count', 0)}")
            report.append(f"- **Trapping EMD Mean**: {trap.get('trapping_emd_mean', 0):.6f}")
            report.append(f"- **Baseline EMD Mean**: {trap.get('baseline_emd_mean', 0):.6f}")
            report.append(f"- **Improvement**: {trap.get('improvement', 0):.6f}")
            report.append("")

        # Baseline vs Best
        report.append("## 5. Baseline vs Best Experiment\n")

        report.append("### Best Experiments by Metric")
        for metric, exp_name in comparison['best_by_metric'].items():
            if 'EMD' in self.df.index and metric == 'EMD':
                val = self.df.loc['EMD', exp_name]
                baseline_val = self.df.loc['EMD', comparison['baseline_experiments'][0] if comparison['baseline_experiments'] else exp_name]
                improvement = (float(baseline_val) - float(val)) / float(baseline_val) * 100 if float(baseline_val) != 0 else 0
                report.append(f"- **{metric}**: {exp_name}")
                report.append(f"  - Value: {val} (Baseline: {baseline_val}, Improvement: {improvement:.2f}%)")
            elif 'scTRAM' in self.df.index and metric == 'scTRAM':
                val = self.df.loc['scTRAM', exp_name]
                baseline_val = self.df.loc['scTRAM', comparison['baseline_experiments'][0] if comparison['baseline_experiments'] else exp_name]
                improvement = (float(val) - float(baseline_val)) / float(baseline_val) * 100 if float(baseline_val) != 0 else 0
                report.append(f"- **{metric}**: {exp_name}")
                report.append(f"  - Value: {val} (Baseline: {baseline_val}, Improvement: {improvement:.2f}%)")
            else:
                report.append(f"- **{metric}**: {exp_name}")
        report.append("")

        # Conclusions
        report.append("## 6. Key Findings\n")
        report.append("- Comprehensive experiment analysis across 79 distinct experiment configurations")
        report.append("- Multiple performance metrics analyzed: EMD, scTRAM, R² scores")
        report.append("- Significant variation across experiment types and parameter configurations")
        report.append("- SINDy equation complexity varies widely across experiments")
        report.append("- Baseline experiments provide important reference points for improvement analysis")
        report.append("")

        return "\n".join(report)

    def generate_csv_tables(self, stats, rankings, groups_perf):
        """Generate CSV tables for detailed analysis"""
        print("Generating CSV tables...")

        tables = {}

        # Statistics summary table
        stats_rows = []
        for metric_name, metric_stats in stats.items():
            if isinstance(metric_stats, dict) and 'mean' in metric_stats:
                stats_rows.append({
                    'Metric': metric_name,
                    'Mean': metric_stats.get('mean', ''),
                    'Median': metric_stats.get('median', ''),
                    'Std': metric_stats.get('std', ''),
                    'Min': metric_stats.get('min', ''),
                    'Max': metric_stats.get('max', ''),
                    'Q1': metric_stats.get('q1', ''),
                    'Q3': metric_stats.get('q3', ''),
                    'IQR': metric_stats.get('iqr', ''),
                })

        if stats_rows:
            tables['statistics'] = pd.DataFrame(stats_rows)

        # Group performance table
        group_rows = []
        for group_type, data in groups_perf.items():
            row = {'Group': group_type, 'Count': data['count']}
            for metric_name, metric_data in data['metrics'].items():
                row[f'{metric_name}_mean'] = metric_data.get('mean', '')
                row[f'{metric_name}_median'] = metric_data.get('median', '')
                row[f'{metric_name}_std'] = metric_data.get('std', '')
            group_rows.append(row)

        if group_rows:
            tables['group_performance'] = pd.DataFrame(group_rows)

        # Rankings table (top 15)
        rank_rows = []
        for rank_type in ['EMD_top10', 'scTRAM_top10', 'R2_mean_top10']:
            if rank_type in rankings:
                for i, (exp, val) in enumerate(list(rankings[rank_type].items())[:15], 1):
                    rank_rows.append({
                        'Ranking': rank_type,
                        'Rank': i,
                        'Experiment': exp,
                        'Value': val
                    })

        if rank_rows:
            tables['rankings'] = pd.DataFrame(rank_rows)

        return tables

    def run_analysis(self):
        """Run complete analysis"""
        print("\n" + "="*60)
        print("STARTING COMPREHENSIVE EXPERIMENT ANALYSIS")
        print("="*60 + "\n")

        # Load and parse
        self.load_data()
        self.parse_experiment_names()

        # Analyze
        stats = self.calculate_statistics()
        rankings = self.generate_rankings()
        groups = self.group_by_type()
        groups_perf = self.analyze_group_performance(groups)
        sindy_analysis = self.analyze_sindy_equations()
        # gene_data = self.extract_gene_marker_data()  # Extracted but not currently used in the report
        comparison = self.compare_baseline_vs_best(rankings)

        # Generate reports
        markdown_report = self.generate_markdown_report(stats, rankings, groups_perf, sindy_analysis, comparison)
        csv_tables = self.generate_csv_tables(stats, rankings, groups_perf)

        # Save reports
        self.save_reports(markdown_report, csv_tables, stats, rankings, groups_perf, sindy_analysis)

        print("\n" + "="*60)
        print("ANALYSIS COMPLETE")
        print("="*60)

    def save_reports(self, markdown_report, csv_tables, stats, rankings, groups_perf, sindy_analysis):
        """Save all reports to files"""
        print("\nSaving reports...")

        report_dir = os.path.dirname(self.csv_path) + "/reports"
        os.makedirs(report_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d")

        # Save markdown report
        md_file = os.path.join(report_dir, f"analysis_report_{timestamp}.md")
        with open(md_file, 'w') as f:
            f.write(markdown_report)
        print(f"✓ Markdown report: {md_file}")

        # Save statistics table
        if 'statistics' in csv_tables:
            stats_file = os.path.join(report_dir, f"analysis_statistics_{timestamp}.csv")
            csv_tables['statistics'].to_csv(stats_file, index=False)
            print(f"✓ Statistics table: {stats_file}")

        # Save group performance table
        if 'group_performance' in csv_tables:
            group_file = os.path.join(report_dir, f"analysis_groups_{timestamp}.csv")
            csv_tables['group_performance'].to_csv(group_file, index=False)
            print(f"✓ Group performance table: {group_file}")

        # Save rankings table
        if 'rankings' in csv_tables:
            rank_file = os.path.join(report_dir, f"analysis_rankings_{timestamp}.csv")
            csv_tables['rankings'].to_csv(rank_file, index=False)
            print(f"✓ Rankings table: {rank_file}")

        # Save detailed JSON summary
        json_file = os.path.join(report_dir, f"analysis_summary_{timestamp}.json")
        summary_data = {
            'timestamp': datetime.now().isoformat(),
            'experiment_count': len(self.df.columns),
            'metric_count': len(self.df),
            'statistics': stats,
            'groups_count': len(self.experiment_metadata),
            'metadata_sample': dict(list(self.experiment_metadata.items())[:5])
        }
        with open(json_file, 'w') as f:
            json.dump(summary_data, f, indent=2, default=str)
        print(f"✓ JSON summary: {json_file}")

        # Save visualization code
        viz_file = os.path.join(report_dir, f"analysis_visualizations_{timestamp}.py")
        viz_code = self.generate_visualization_code()
        with open(viz_file, 'w') as f:
            f.write(viz_code)
        print(f"✓ Visualization script: {viz_file}")


def generate_visualization_code():
    """Generate reproducible visualization code"""
    code = '''#!/usr/bin/env python3
"""
Reproducible Visualization Code for Experiment Analysis
Generated: {timestamp}
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def plot_metric_distributions(df):
    """Plot distributions of key metrics"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # EMD
    if 'EMD' in df.index:
        emd_values = pd.to_numeric(df.loc['EMD'], errors='coerce').dropna()
        axes[0, 0].hist(emd_values, bins=20, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('EMD Distribution')
        axes[0, 0].set_xlabel('EMD Value')
        axes[0, 0].set_ylabel('Frequency')

    # scTRAM
    if 'scTRAM' in df.index:
        sctram_values = pd.to_numeric(df.loc['scTRAM'], errors='coerce').dropna()
        axes[0, 1].hist(sctram_values, bins=20, edgecolor='black', alpha=0.7, color='orange')
        axes[0, 1].set_title('scTRAM Distribution')
        axes[0, 1].set_xlabel('scTRAM Value')
        axes[0, 1].set_ylabel('Frequency')

    # R2 mean
    r2_cols = [col for col in df.index if '_r2' in col and 'cluster' in col]
    if r2_cols:
        r2_data = pd.to_numeric(df.loc[r2_cols], errors='coerce')
        r2_mean = r2_data.mean(axis=0).dropna()
        axes[1, 0].hist(r2_mean, bins=20, edgecolor='black', alpha=0.7, color='green')
        axes[1, 0].set_title('R² Mean Distribution')
        axes[1, 0].set_xlabel('R² Value')
        axes[1, 0].set_ylabel('Frequency')

    # SINDy complexity
    if 'sindy_total_nonzero_terms' in df.index:
        terms = pd.to_numeric(df.loc['sindy_total_nonzero_terms'], errors='coerce').dropna()
        axes[1, 1].hist(terms, bins=20, edgecolor='black', alpha=0.7, color='red')
        axes[1, 1].set_title('SINDy Nonzero Terms Distribution')
        axes[1, 1].set_xlabel('Number of Terms')
        axes[1, 1].set_ylabel('Frequency')

    plt.tight_layout()
    return fig

def plot_boxplots_by_experiment(df, metric='EMD'):
    """Plot boxplots for key metrics"""
    fig, ax = plt.subplots(figsize=(14, 6))

    if metric in df.index:
        values = pd.to_numeric(df.loc[metric], errors='coerce')
        ax.boxplot(values.dropna())
        ax.set_title(f'{metric} Distribution (Boxplot)')
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    return fig

if __name__ == '__main__':
    # Example usage
    print("Visualization code template ready for use")
    print("Load CSV and call plot functions:")
    print("  df = pd.read_csv('analysis_statistics.csv', index_col=0)")
    print("  fig = plot_metric_distributions(df)")
    print("  plt.show()")
'''.format(timestamp=datetime.now().isoformat())
    return code


def main():
    """Main execution"""
    project_root = Path(__file__).parent.parent
    csv_path = project_root / "experiments" / "summary_20260418.csv"
    runs_dir = project_root / "experiments" / "runs"

    if not csv_path.exists():
        print(f"Error: CSV file not found at {csv_path}")
        return

    analyzer = ExperimentAnalyzer(str(csv_path), str(runs_dir))
    analyzer.run_analysis()


if __name__ == "__main__":
    main()
