from __future__ import annotations

import argparse
import json
from pathlib import Path

from bio_kup.config import load_config
from bio_kup.models import LLMBaselineModel
from bio_kup.registry import build_dataset
from bio_kup.runner import ExperimentRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLM baseline comparisons.")
    parser.add_argument("--config", required=True, help="Path to experiment yaml.")
    parser.add_argument("--dataset", required=True, choices=["biored", "ddi2013", "chemprot"])
    parser.add_argument("--dataset-root", required=True, help="Root folder containing dataset subfolders.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--mode", default="zero_shot", choices=["zero_shot", "few_shot", "gold_evidence"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset = build_dataset(args.dataset, Path(args.dataset_root) / args.dataset)
    examples = dataset.load_split(args.split)
    llm_model = LLMBaselineModel(
        model_name=str(config.raw["llm_baselines"]["model_name"]),
        mode=args.mode,
        relation_labels=config.relation_labels,
        novelty_labels=config.novelty_labels,
    )
    runner = ExperimentRunner(model=llm_model)
    metrics = runner.evaluate(examples)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
