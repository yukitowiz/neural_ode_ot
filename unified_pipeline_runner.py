import argparse
import os
from datetime import datetime
from pipeline.config import Config
from pipeline.workflow import NeuralODEPipeline

def main():
    parser = argparse.ArgumentParser(description="Unified Pipeline Runner (Refactored to use 'pipeline' framework)")
    parser.add_argument("--version", type=str, default="v13", help="Legacy version name (for backward compatibility)")
    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--target_name", type=str, default="", choices=("x_gene_features", "NODE_trajectory", "position", "velocity", "acceleration", "integrated", "dynamic_features"), help="Target name to run")
    args = parser.parse_args()

    # Load config with legacy support
    if args.config:
        cfg = Config.from_yaml(args.config)
        if args.target_name:
            cfg.target_name = args.target_name
    else:
        cfg = Config()

    # Setup output directory (use modules naming convention: exp_NAME_YYYYMMDD_HHMMSS_PID)
    if args.out_dir:
        cfg.output_dir = args.out_dir
    else:
        config_name = os.path.basename(args.config).replace('.yaml', '') if args.config else 'exp'
        import os as os_module
        pid = os_module.getpid()
        cfg.output_dir = f"./{config_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{pid}"

    # Print output directory at the very start
    print(f"[INFO] Output directory will be: {os.path.abspath(cfg.output_dir)}")

    # Run the unified pipeline
    pipeline = NeuralODEPipeline(cfg)
    pipeline.run()

if __name__ == "__main__":
    main()
