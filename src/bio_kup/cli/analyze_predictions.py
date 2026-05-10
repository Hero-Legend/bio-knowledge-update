from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from bio_kup.registry import build_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze exported prediction records.")
    parser.add_argument("--predictions", required=True, help="Path to prediction jsonl file.")
    parser.add_argument("--output", help="Optional path to save the analysis json.")
    parser.add_argument("--dataset", choices=["biored", "ddi2013", "chemprot"], help="Dataset name for context lookup.")
    parser.add_argument("--dataset-root", help="Root folder containing dataset subfolders.")
    parser.add_argument("--split", default="dev", help="Split used to generate predictions.")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top items to keep per error bucket.")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_context_index(dataset: str | None, dataset_root: str | None, split: str) -> dict[tuple[str, str], dict[str, Any]]:
    if not dataset or not dataset_root:
        return {}

    adapter = build_dataset(dataset, Path(dataset_root) / dataset)
    documents = adapter.load_split(split)
    context_index: dict[tuple[str, str], dict[str, Any]] = {}
    for document in documents:
        for pair_index, pair in enumerate(document.candidate_pairs):
            pair_id = f"{document.document_id}:{pair_index}"
            context_index[(document.document_id, pair_id)] = {
                "sentences": document.sentences,
                "document_text": document.document_text,
                "gold_relation": pair.relation_label,
                "gold_evidence_sentence_ids": pair.evidence_sentence_ids,
                "gold_novelty": pair.novelty_label,
            }
    return context_index


def confidence_from_scores(scores: dict[str, float], label: str | None) -> float:
    if not label:
        return 0.0
    return float(scores.get(label, 0.0))


def serialize_case(record: dict[str, Any], context: dict[str, Any] | None) -> dict[str, Any]:
    case = {
        "document_id": record.get("document_id"),
        "pair_id": record.get("pair_id"),
        "head_text": record.get("head_text"),
        "tail_text": record.get("tail_text"),
        "head_type": record.get("head_type"),
        "tail_type": record.get("tail_type"),
        "gold_relation": record.get("gold_relation"),
        "pred_relation": record.get("pred_relation"),
        "gold_novelty": record.get("gold_novelty"),
        "pred_novelty": record.get("pred_novelty"),
        "gold_evidence_sentence_ids": record.get("gold_evidence_sentence_ids", []),
        "pred_evidence_sentence_ids": record.get("pred_evidence_sentence_ids", []),
        "pred_relation_confidence": confidence_from_scores(
            record.get("relation_scores", {}),
            record.get("pred_relation"),
        ),
        "pred_novelty_confidence": confidence_from_scores(
            record.get("novelty_scores", {}),
            record.get("pred_novelty"),
        ),
    }
    if context:
        case["sentences"] = context.get("sentences", [])
    return case


def analyze_records(
    records: list[dict[str, Any]],
    context_index: dict[tuple[str, str], dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    summary = Counter()
    relation_confusions: Counter[tuple[str, str]] = Counter()
    novelty_confusions: Counter[tuple[str, str]] = Counter()
    relation_errors_by_label: dict[str, int] = defaultdict(int)
    evidence_miss_by_relation: dict[str, int] = defaultdict(int)
    hard_cases: list[dict[str, Any]] = []

    for record in records:
        gold_relation = record.get("gold_relation")
        pred_relation = record.get("pred_relation")
        gold_novelty = record.get("gold_novelty")
        pred_novelty = record.get("pred_novelty")
        gold_evidence = set(record.get("gold_evidence_sentence_ids", []))
        pred_evidence = set(record.get("pred_evidence_sentence_ids", []))
        relation_ok = gold_relation == pred_relation
        novelty_ok = gold_novelty == pred_novelty if gold_novelty is not None else True
        evidence_ok = gold_evidence == pred_evidence

        summary["total_examples"] += 1
        summary["relation_correct"] += int(relation_ok)
        summary["novelty_total"] += int(gold_novelty is not None)
        summary["novelty_correct"] += int(gold_novelty is not None and novelty_ok)
        summary["evidence_exact_match"] += int(evidence_ok)
        summary["full_correct"] += int(relation_ok and novelty_ok and evidence_ok)

        if not relation_ok:
            relation_confusions[(str(gold_relation), str(pred_relation))] += 1
            relation_errors_by_label[str(gold_relation)] += 1
        if gold_novelty is not None and not novelty_ok:
            novelty_confusions[(str(gold_novelty), str(pred_novelty))] += 1
        if not evidence_ok:
            evidence_miss_by_relation[str(gold_relation)] += 1

        context = context_index.get((str(record.get("document_id")), str(record.get("pair_id"))))
        if (not relation_ok) or (gold_novelty is not None and not novelty_ok):
            hard_cases.append(serialize_case(record, context))

    hard_cases.sort(key=lambda item: item.get("pred_relation_confidence", 0.0), reverse=True)

    total_examples = max(summary["total_examples"], 1)
    novelty_total = max(summary["novelty_total"], 1)
    analysis = {
        "summary": {
            "total_examples": summary["total_examples"],
            "relation_accuracy": summary["relation_correct"] / total_examples,
            "evidence_exact_match": summary["evidence_exact_match"] / total_examples,
            "novelty_accuracy": summary["novelty_correct"] / novelty_total if summary["novelty_total"] else 0.0,
            "full_correct_rate": summary["full_correct"] / novelty_total if summary["novelty_total"] else 0.0,
        },
        "top_relation_confusions": [
            {"gold": gold, "pred": pred, "count": count}
            for (gold, pred), count in relation_confusions.most_common(top_k)
        ],
        "top_novelty_confusions": [
            {"gold": gold, "pred": pred, "count": count}
            for (gold, pred), count in novelty_confusions.most_common(top_k)
        ],
        "relation_error_by_label": [
            {"label": label, "count": count}
            for label, count in sorted(relation_errors_by_label.items(), key=lambda item: item[1], reverse=True)[:top_k]
        ],
        "evidence_miss_by_relation": [
            {"label": label, "count": count}
            for label, count in sorted(evidence_miss_by_relation.items(), key=lambda item: item[1], reverse=True)[:top_k]
        ],
        "high_confidence_errors": hard_cases[:top_k],
    }
    return analysis


def main() -> None:
    args = parse_args()
    prediction_path = Path(args.predictions)
    records = load_jsonl(prediction_path)
    context_index = build_context_index(args.dataset, args.dataset_root, args.split)
    analysis = analyze_records(records, context_index, args.top_k)
    rendered = json.dumps(analysis, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
