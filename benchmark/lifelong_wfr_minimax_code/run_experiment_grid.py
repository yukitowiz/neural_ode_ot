#!/usr/bin/env python3
"""Generate nested designs used to estimate empirical risk increments."""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path

CONDITIONS={
 'oracle_dense_noiseless':dict(scenario='oracle_dense',noise=0.,conf=0.),
 'finite_noiseless':dict(scenario='brainspan_gtex_like',noise=0.,conf=0.),
 'finite_noisy':dict(scenario='brainspan_gtex_like',noise=.18,conf=0.),
 'finite_noisy_confounded':dict(scenario='brainspan_gtex_like',noise=.18,conf=1.),
}

def run(cmd): print('+',' '.join(map(str,cmd)),flush=True); subprocess.run(cmd,check=True)
def main():
 p=argparse.ArgumentParser(); p.add_argument('--output-root',type=Path,default=Path('risk_grid')); p.add_argument('--n-genes',type=int,default=20000); p.add_argument('--n-samples',type=int,default=1000); p.add_argument('--replicates',type=int,default=3); p.add_argument('--generate-only',action='store_true'); a=p.parse_args()
 here=Path(__file__).resolve().parent
 for name,c in CONDITIONS.items():
  out=a.output_root/name
  run([sys.executable,str(here/'simulate_lifelong_anndata.py'),'--output-root',str(out),'--n-genes',str(a.n_genes),'--n-samples',str(a.n_samples),'--replicates',str(a.replicates),'--scenarios',c['scenario'],'--noise-sd',str(c['noise']),'--confounding-strength',str(c['conf'])])
if __name__=='__main__': main()
