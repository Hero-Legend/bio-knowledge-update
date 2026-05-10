from __future__ import annotations

import argparse
import json
from pathlib import Path

from bio_kup.config import load_config
from bio_kup.models import LLMBaselineModel
from bio_kup.registry import build_dataset, build_model
from bio_kup.runner import ExperimentRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full experiment bundle.")
    parser.add_argument("--config", required=True, help="Path to experiment yaml.")
    parser.add_argument("--dataset-root", required=True, help="Root folder containing dataset subfolders.")
    parser.add_argument("--split", default="test", help="Split name to evaluate.")
    return parser.parse_args()


def evaluate_dataset(dataset_name: str, dataset_root: Path, model) -> dict[str, float]:
    dataset = build_dataset(dataset_name, dataset_root / dataset_name)
    examples = dataset.load_split("test")
    runner = ExperimentRunner(model=model)
    return runner.evaluate(examples)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_root = Path(args.dataset_root)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    main_model = build_model(config)
    datasets = [config.primary_dataset, *config.auxiliary_datasets]
    results: dict[str, dict[str, float]] = {}

    for dataset_name in datasets:
        dataset = build_dataset(dataset_name, dataset_root / dataset_name)
        examples = dataset.load_split(args.split)
        results[f"{dataset_name}:{config.model_type}"] = ExperimentRunner(model=main_model).evaluate(examples)

    if config.llm_enabled:
        llm_modes = []
        llm_raw = config.raw["llm_baselines"]
        if llm_raw.get("run_zero_shot", False):
            llm_modes.append("zero_shot")
        if llm_raw.get("run_few_shot", False):
            llm_modes.append("few_shot")
        if llm_raw.get("run_with_gold_evidence", False):
            llm_modes.append("gold_evidence")

        for mode in llm_modes:
            llm_model = LLMBaselineModel(
                model_name=str(llm_raw["model_name"]),
                mode=mode,
                relation_labels=config.relation_labels,
                novelty_labels=config.novelty_labels,
            )
            for dataset_name in datasets:
                dataset = build_dataset(dataset_name, dataset_root / dataset_name)
                examples = dataset.load_split(args.split)
                key = f"{dataset_name}:llm_{mode}"
                results[key] = ExperimentRunner(model=llm_model).evaluate(examples)

    output_path = output_dir / f"bundle_{args.split}_metrics.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
