from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bio_kup.registry import build_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect one dataset split.")
    parser.add_argument("--dataset", required=True, choices=["biored", "ddi2013", "chemprot"])
    parser.add_argument("--dataset-root", required=True, help="Root folder containing dataset subfolders.")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = build_dataset(args.dataset, Path(args.dataset_root) / args.dataset)
    full_examples = dataset.load_split(args.split)
    examples = full_examples[: args.limit]
    relation_counter: Counter[str] = Counter()
    novelty_counter: Counter[str] = Counter()
    sentence_lengths: list[int] = []

    for example in full_examples:
        sentence_lengths.append(len(example.sentences))
        for pair in example.candidate_pairs:
            relation_counter[pair.relation_label] += 1
            if pair.novelty_label is not None:
                novelty_counter[pair.novelty_label] += 1

    payload = {
        "summary": {
            "dataset": args.dataset,
            "split": args.split,
            "documents": len(full_examples),
            "pairs": sum(len(example.candidate_pairs) for example in full_examples),
            "avg_sentences_per_document": (sum(sentence_lengths) / len(sentence_lengths)) if sentence_lengths else 0.0,
            "relation_distribution": dict(relation_counter.most_common()),
            "novelty_distribution": dict(novelty_counter.most_common()),
        },
        "preview": [
            {
                "document_id": example.document_id,
                "dataset_name": example.dataset_name,
                "num_sentences": len(example.sentences),
                "num_entities": len(example.entities),
                "num_pairs": len(example.candidate_pairs),
            }
            for example in examples
        ],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
