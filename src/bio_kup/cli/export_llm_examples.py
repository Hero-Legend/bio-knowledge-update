from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from bio_kup.config import load_config
from bio_kup.data import flatten_documents
from bio_kup.registry import build_dataset
from bio_kup.schemas import PairExample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export dataset examples for external LLM baseline experiments.")
    parser.add_argument("--config", help="Optional experiment YAML used to source relation and novelty labels.")
    parser.add_argument("--dataset", required=True, choices=["biored", "cdr", "ddi2013", "gda", "chemprot"])
    parser.add_argument("--dataset-root", required=True, help="Root folder containing dataset subfolders.")
    parser.add_argument("--split", default="dev")
    parser.add_argument(
        "--phase",
        required=True,
        choices=["relation_only", "joint_task"],
        help="Export full relation-only inputs or curated joint-task subset inputs.",
    )
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument(
        "--subset-size",
        type=int,
        default=150,
        help="Target subset size for joint-task export. Ignored for relation_only.",
    )
    parser.add_argument(
        "--relation-subset-size",
        type=int,
        default=0,
        help="Optional stratified subset size for relation_only export. A value of 0 exports all pairs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-gold",
        action="store_true",
        help="Include gold labels in exported records for offline evaluation or manual checking.",
    )
    parser.add_argument(
        "--summary-output",
        help="Optional JSON file summarizing export counts and subset composition.",
    )
    return parser.parse_args()


def load_labels(args: argparse.Namespace, pairs: list[PairExample]) -> tuple[list[str], list[str]]:
    if args.config:
        config = load_config(args.config)
        return config.relation_labels, config.novelty_labels

    relation_labels = sorted({pair.relation_label for pair in pairs})
    novelty_labels = sorted({pair.novelty_label for pair in pairs if pair.novelty_label is not None})
    return relation_labels, novelty_labels


def relation_group(label: str) -> str:
    lowered = label.lower()
    if lowered in {"none", "no_relation", "no-relation"}:
        return "none"
    if label == "Association":
        return "association"
    if label == "Positive_Correlation":
        return "positive"
    if label == "Negative_Correlation":
        return "negative"
    return "other"


def build_sentence_rows(pair: PairExample) -> list[dict[str, Any]]:
    return [{"sentence_id": idx, "text": sentence} for idx, sentence in enumerate(pair.sentences)]


def build_relation_record(
    pair: PairExample,
    relation_labels: list[str],
    include_gold: bool,
) -> dict[str, Any]:
    record = {
        "phase": "relation_only",
        "dataset_name": pair.dataset_name,
        "document_id": pair.document_id,
        "pair_id": pair.pair_id,
        "head_text": pair.head_text,
        "head_type": pair.head_type,
        "tail_text": pair.tail_text,
        "tail_type": pair.tail_type,
        "document_text": pair.document_text,
        "relation_label_set": relation_labels,
    }
    if include_gold:
        record["gold_relation"] = pair.relation_label
    return record


def build_joint_record(
    pair: PairExample,
    relation_labels: list[str],
    novelty_labels: list[str],
    include_gold: bool,
) -> dict[str, Any]:
    record = {
        "phase": "joint_task",
        "dataset_name": pair.dataset_name,
        "document_id": pair.document_id,
        "pair_id": pair.pair_id,
        "head_text": pair.head_text,
        "head_type": pair.head_type,
        "tail_text": pair.tail_text,
        "tail_type": pair.tail_type,
        "sentences": build_sentence_rows(pair),
        "relation_label_set": relation_labels,
        "novelty_label_set": novelty_labels,
    }
    if include_gold:
        record["gold_relation"] = pair.relation_label
        record["gold_evidence_sentence_ids"] = pair.evidence_sentence_ids
        record["gold_novelty"] = pair.novelty_label
    return record


def joint_bucket_key(pair: PairExample) -> tuple[str, str, str]:
    evidence_bucket = "multi_evidence" if len(pair.evidence_sentence_ids) > 1 else "single_evidence"
    novelty_bucket = pair.novelty_label or "none"
    relation_bucket = relation_group(pair.relation_label)
    return novelty_bucket, evidence_bucket, relation_bucket


def select_joint_subset(pairs: list[PairExample], subset_size: int, seed: int) -> list[PairExample]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str, str], list[PairExample]] = defaultdict(list)
    for pair in pairs:
        buckets[joint_bucket_key(pair)].append(pair)

    for bucket_pairs in buckets.values():
        rng.shuffle(bucket_pairs)

    ordered_buckets = sorted(
        buckets.items(),
        key=lambda item: (
            item[0][0],  # novelty
            item[0][1],  # evidence size
            item[0][2],  # relation bucket
        ),
    )

    selected: list[PairExample] = []
    cursor = 0
    while len(selected) < min(subset_size, len(pairs)):
        any_added = False
        for _, bucket_pairs in ordered_buckets:
            if cursor < len(bucket_pairs) and len(selected) < subset_size:
                selected.append(bucket_pairs[cursor])
                any_added = True
        if not any_added:
            break
        cursor += 1

    return selected


def select_relation_subset(pairs: list[PairExample], subset_size: int, seed: int) -> list[PairExample]:
    if subset_size <= 0 or subset_size >= len(pairs):
        return pairs
    rng = random.Random(seed)
    buckets: dict[str, list[PairExample]] = defaultdict(list)
    for pair in pairs:
        buckets[relation_group(pair.relation_label)].append(pair)
    for bucket_pairs in buckets.values():
        rng.shuffle(bucket_pairs)

    ordered_buckets = sorted(buckets.items(), key=lambda item: item[0])
    selected: list[PairExample] = []
    cursor = 0
    while len(selected) < min(subset_size, len(pairs)):
        any_added = False
        for _, bucket_pairs in ordered_buckets:
            if cursor < len(bucket_pairs) and len(selected) < subset_size:
                selected.append(bucket_pairs[cursor])
                any_added = True
        if not any_added:
            break
        cursor += 1
    return selected


def summarize_pairs(pairs: list[PairExample]) -> dict[str, Any]:
    relation_counts = Counter(pair.relation_label for pair in pairs)
    novelty_counts = Counter(pair.novelty_label or "none" for pair in pairs)
    evidence_counts = Counter("multi_evidence" if len(pair.evidence_sentence_ids) > 1 else "single_evidence" for pair in pairs)
    group_counts = Counter(relation_group(pair.relation_label) for pair in pairs)
    return {
        "num_pairs": len(pairs),
        "relation_distribution": dict(sorted(relation_counts.items())),
        "novelty_distribution": dict(sorted(novelty_counts.items())),
        "evidence_distribution": dict(sorted(evidence_counts.items())),
        "relation_group_distribution": dict(sorted(group_counts.items())),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    dataset = build_dataset(args.dataset, Path(args.dataset_root) / args.dataset)
    documents = dataset.load_split(args.split)
    pairs = flatten_documents(documents)
    relation_labels, novelty_labels = load_labels(args, pairs)

    if args.phase == "relation_only":
        exported_pairs = select_relation_subset(pairs, args.relation_subset_size, args.seed)
        rows = [build_relation_record(pair, relation_labels, args.include_gold) for pair in exported_pairs]
    else:
        exported_pairs = select_joint_subset(pairs, args.subset_size, args.seed)
        rows = [
            build_joint_record(pair, relation_labels, novelty_labels, args.include_gold)
            for pair in exported_pairs
        ]

    output_path = Path(args.output)
    write_jsonl(output_path, rows)

    if args.summary_output:
        summary = {
            "dataset": args.dataset,
            "split": args.split,
            "phase": args.phase,
            "seed": args.seed,
            "include_gold": bool(args.include_gold),
            "relation_labels": relation_labels,
            "novelty_labels": novelty_labels,
            "source_summary": summarize_pairs(pairs),
            "export_summary": summarize_pairs(exported_pairs),
            "output_path": str(output_path),
        }
        summary_path = Path(args.summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
