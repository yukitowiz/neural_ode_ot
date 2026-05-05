from __future__ import annotations

import argparse

from pipeline.config import Config


def main() -> None:
    parser = argparse.ArgumentParser(description="Refactored Neural ODE OT pipeline")
    parser.add_argument("--config", type=str, default=None, help="YAML/JSON config file")
    parser.add_argument("--dry-run", action="store_true", help="Load config only")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else Config()
    if args.dry_run:
        print(cfg)
        return

    from pipeline.workflow import NeuralODEPipeline

    pipeline = NeuralODEPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
