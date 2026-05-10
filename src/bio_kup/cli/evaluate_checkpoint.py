from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from bio_kup.config import load_config
from bio_kup.registry import build_dataset
from bio_kup.training import (
    build_loaders,
    build_trainable_model,
    create_label_vocab,
    evaluate_model,
    evaluate_model_with_utility_records,
    write_prediction_dump,
    write_utility_prediction_dump,
)
from bio_kup.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on the configured dev split.")
    parser.add_argument("--config", required=True, help="Path to experiment yaml.")
    parser.add_argument("--dataset-root", required=True, help="Root folder containing dataset subfolders.")
    parser.add_argument(
        "--checkpoint",
        help="Optional checkpoint path. Defaults to <output_dir>/best_model.pt.",
    )
    parser.add_argument("--output", help="Optional metrics json output path.")
    parser.add_argument("--predictions-output", help="Optional prediction jsonl output path.")
    parser.add_argument("--utility-predictions-output", help="Optional utility-view prediction jsonl output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    set_seed(int(config.raw["experiment"]["seed"]))
    dataset = build_dataset(config.primary_dataset, Path(args.dataset_root) / config.primary_dataset)
    label_vocab = create_label_vocab(config)
    bundle = build_loaders(config, dataset, label_vocab)
    model = build_trainable_model(config, label_vocab, bundle.tokenizer, bundle.train_pairs)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else (config.output_dir / "best_model.pt")
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if args.utility_predictions_output:
        metrics, records, utility_records = evaluate_model_with_utility_records(model, bundle.dev_loader, device, config)
    else:
        metrics, records = evaluate_model(model, bundle.dev_loader, device, config)
        utility_records = []

    rendered = json.dumps(metrics, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    if args.predictions_output:
        write_prediction_dump(Path(args.predictions_output), records)
    if args.utility_predictions_output:
        write_utility_prediction_dump(Path(args.utility_predictions_output), utility_records)
    print(rendered)


if __name__ == "__main__":
    main()
