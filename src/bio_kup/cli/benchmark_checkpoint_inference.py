from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from bio_kup.config import load_config
from bio_kup.data import PairDataset, move_batch_to_device
from bio_kup.registry import build_dataset
from bio_kup.training import (
    batch_to_prediction_records,
    build_loaders,
    build_trainable_model,
    create_label_vocab,
)
from bio_kup.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark inference latency for a saved checkpoint.")
    parser.add_argument("--config", required=True, help="Path to experiment yaml.")
    parser.add_argument("--dataset-root", required=True, help="Root folder containing dataset subfolders.")
    parser.add_argument("--checkpoint", help="Optional checkpoint path. Defaults to <output_dir>/best_model.pt.")
    parser.add_argument("--subset-jsonl", help="Optional exported JSONL used to filter pair ids.")
    parser.add_argument("--split", default="dev", help="Dataset split to benchmark (default: dev).")
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument("--max-examples", type=int, help="Optional maximum number of pair examples.")
    parser.add_argument("--output", help="Optional output JSON path.")
    return parser.parse_args()


def load_subset_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    subset_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pair_id = str(row.get("pair_id", "")).strip()
            if pair_id:
                subset_ids.add(pair_id)
    return subset_ids


def parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def bytes_to_millions(value: int) -> float:
    return value / 1_000_000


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

    subset_ids = load_subset_ids(Path(args.subset_jsonl) if args.subset_jsonl else None)
    pair_examples = [pair for pair in bundle.dev_pairs if not subset_ids or pair.pair_id in subset_ids]
    if args.max_examples is not None:
        pair_examples = pair_examples[: args.max_examples]

    if not pair_examples:
        raise SystemExit("No matching pair examples were found for benchmarking.")

    dataloader = DataLoader(
        PairDataset(pair_examples),
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=bundle.dev_loader.collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    total_time = 0.0
    total_pairs = 0
    total_batches = 0

    with torch.no_grad():
        for batch_index, batch in enumerate(dataloader):
            pair_batch = batch["pair_examples"]
            model_batch = move_batch_to_device(batch, device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            outputs = model(**model_batch)
            _ = batch_to_prediction_records(
                batch={**model_batch, "pair_examples": pair_batch},
                forward_output=outputs,
                relation_labels=config.relation_labels,
                novelty_labels=config.novelty_labels,
                max_evidence_sentences=config.max_evidence_sentences,
                evidence_threshold=config.evidence_threshold,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start

            if batch_index < args.warmup_batches:
                continue

            total_time += elapsed
            total_pairs += len(pair_batch)
            total_batches += 1

    if total_pairs == 0:
        raise SystemExit("No timed batches were recorded. Reduce --warmup-batches or increase examples.")

    payload = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "split": args.split,
        "subset_jsonl": str(Path(args.subset_jsonl).resolve()) if args.subset_jsonl else None,
        "device": str(device),
        "model_type": config.model_type,
        "encoder_name": config.encoder_name,
        "parameter_count": parameter_count(model),
        "parameter_count_millions": round(bytes_to_millions(parameter_count(model)), 3),
        "timed_batches": total_batches,
        "timed_pairs": total_pairs,
        "total_time_seconds": round(total_time, 6),
        "avg_batch_latency_seconds": round(total_time / total_batches, 6),
        "avg_pair_latency_seconds": round(total_time / total_pairs, 6),
        "pairs_per_second": round(total_pairs / total_time, 6),
    }

    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
