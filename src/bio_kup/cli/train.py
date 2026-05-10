from __future__ import annotations

import argparse
import json
from pathlib import Path

from bio_kup.config import load_config
from bio_kup.registry import build_dataset
from bio_kup.training import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline or evidence-first experiments.")
    parser.add_argument("--config", required=True, help="Path to experiment yaml.")
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Root folder containing dataset subfolders such as biored, ddi2013, and chemprot.",
    )
    parser.add_argument("--split", default="dev", help="Dataset split to evaluate.")
    parser.add_argument(
        "--monitor-split",
        default="dev",
        help="Dataset split used for early stopping and best-checkpoint selection.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_name = config.primary_dataset
    dataset_root = Path(args.dataset_root) / dataset_name
    dataset = build_dataset(dataset_name, dataset_root)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    final_eval_split = args.split if args.split != args.monitor_split else None
    metrics = train(
        config=config,
        dataset=dataset,
        output_dir=output_dir,
        eval_split=args.monitor_split,
        final_eval_split=final_eval_split,
    )
    output_path = output_dir / f"{dataset_name}_{args.split}_metrics.json"
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
