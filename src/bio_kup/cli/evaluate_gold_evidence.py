from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from bio_kup.config import load_config
from bio_kup.metrics import (
    PredictionRecord,
    evidence_metrics,
    joint_metrics,
    novelty_metrics,
    relation_metrics,
    utility_metrics,
)
from bio_kup.registry import build_dataset
from bio_kup.training import (
    batch_to_prediction_records,
    build_loaders,
    build_trainable_model,
    build_utility_view_records,
    create_label_vocab,
)
from bio_kup.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an evidence-first checkpoint with gold evidence injected.")
    parser.add_argument("--config", required=True, help="Path to experiment yaml.")
    parser.add_argument("--dataset-root", required=True, help="Root folder containing dataset subfolders.")
    parser.add_argument("--checkpoint", help="Optional checkpoint path. Defaults to <output_dir>/best_model.pt.")
    parser.add_argument("--output", help="Optional metrics json output path.")
    parser.add_argument("--predictions-output", help="Optional calibrated prediction jsonl output path.")
    return parser.parse_args()


def write_prediction_dump(path: Path, records: list[PredictionRecord]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = {
                "document_id": record.document_id,
                "pair_id": record.pair_id,
                "dataset_name": record.dataset_name,
                "head_text": record.head_text,
                "tail_text": record.tail_text,
                "head_type": record.head_type,
                "tail_type": record.tail_type,
                "head_id": record.gold.head_id,
                "tail_id": record.gold.tail_id,
                "gold_relation": record.gold.relation_label,
                "pred_relation": record.pred.relation_label,
                "gold_evidence_sentence_ids": record.gold.evidence_sentence_ids,
                "pred_evidence_sentence_ids": record.pred.evidence_sentence_ids,
                "gold_novelty": record.gold.novelty_label,
                "pred_novelty": record.pred.novelty_label,
                "relation_scores": record.pred.relation_scores,
                "evidence_scores": record.pred.evidence_scores,
                "novelty_scores": record.pred.novelty_scores,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if config.model_type != "evidence_first":
        raise ValueError("Gold evidence evaluation currently supports only evidence_first models.")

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
    model.eval()

    records: list[PredictionRecord] = []
    utility_records = []
    with torch.no_grad():
        for batch in bundle.dev_loader:
            pair_examples = batch["pair_examples"]
            model_batch = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    model_batch[key] = value.to(device)
                else:
                    model_batch[key] = value
            outputs = model(**model_batch, evidence_mask_override=model_batch["evidence_targets"])
            model_batch["pair_examples"] = pair_examples
            batch_records = batch_to_prediction_records(
                batch=model_batch,
                forward_output=outputs,
                relation_labels=config.relation_labels,
                novelty_labels=config.novelty_labels,
                max_evidence_sentences=config.max_evidence_sentences,
                evidence_threshold=config.evidence_threshold,
            )
            for record in batch_records:
                record.pred.evidence_sentence_ids = list(record.gold.evidence_sentence_ids)
                record.pred.evidence_scores = {idx: 1.0 for idx in record.gold.evidence_sentence_ids}
            records.extend(batch_records)
            utility_records.extend(
                build_utility_view_records(
                    model=model,
                    batch=batch,
                    device=device,
                    config=config,
                    base_records=batch_records,
                )
            )

    metrics: dict[str, float] = {}
    metrics.update(relation_metrics(records))
    metrics.update(evidence_metrics(records))
    metrics.update(novelty_metrics(records))
    metrics.update(joint_metrics(records))
    metrics.update(utility_metrics(utility_records))

    rendered = json.dumps(metrics, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    if args.predictions_output:
        write_prediction_dump(Path(args.predictions_output), records)
    print(rendered)


if __name__ == "__main__":
    main()
