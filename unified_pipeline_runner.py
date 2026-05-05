import argparse
import os
from datetime import datetime
from pipeline.config import Config
from pipeline.workflow import NeuralODEPipeline

def main():
    parser = argparse.ArgumentParser(description="Unified Pipeline Runner (Refactored to use 'pipeline' framework)")
    parser.add_argument("--version", type=str, default="v13", help="Legacy version name (for backward compatibility)")
    parser.add_argument("--config", type=str, default=None, help="YAML/JSON config file")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    # Load config with legacy support
    if args.config:
        cfg = Config.from_yaml(args.config)
    else:
        cfg = Config()

    # Setup output directory
    if args.out_dir:
        cfg.output_dir = args.out_dir
    else:
        # Match legacy naming convention
        cfg.output_dir = f"./results_{args.version}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Run the unified pipeline
    pipeline = NeuralODEPipeline(cfg)
    pipeline.run()

if __name__ == "__main__":
    main()
