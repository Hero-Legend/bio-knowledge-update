from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sklearn.metrics import f1_score

from bio_kup.registry import build_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze prediction performance across BioRED difficulty strata."
    )
    parser.add_argument(
        "--prediction",
        nargs=2,
        action="append",
        metavar=("NAME", "JSONL"),
        required=True,
        help="Named prediction file. Can be repeated.",
    )
    parser.add_argument("--dataset", default="biored", help="Dataset name for context lookup.")
    parser.add_argument("--dataset-root", help="Root folder containing dataset subfolders.")
    parser.add_argument("--split", default="dev", help="Dataset split for context lookup.")
    parser.add_argument("--output-json", required=True, help="Path to write detailed JSON output.")
    parser.add_argument("--output-csv", required=True, help="Path to write flat CSV output.")
    parser.add_argument("--output-md", required=True, help="Path to write Markdown summary.")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def record_key(record: dict[str, Any]) -> tuple[str, str]:
    return str(record.get("document_id")), str(record.get("pair_id"))


def build_context_index(
    dataset: str,
    dataset_root: str | None,
    split: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    if not dataset_root:
        return {}

    adapter = build_dataset(dataset, Path(dataset_root) / dataset)
    documents = adapter.load_split(split)
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for document in documents:
        entity_by_id = {}
        for entity in document.entities:
            entity_by_id[entity.entity_id] = entity
            for alias in entity.entity_id.replace("|", ",").split(","):
                alias = alias.strip()
                if alias:
                    entity_by_id[alias] = entity
        for pair_index, pair in enumerate(document.candidate_pairs):
            pair_id = f"{document.document_id}:{pair_index}"
            head = entity_by_id.get(pair.head_id)
            tail = entity_by_id.get(pair.tail_id)
            index[(document.document_id, pair_id)] = {
                "sentences": list(document.sentences),
                "num_sentences": len(document.sentences),
                "head_text": getattr(head, "text", None),
                "tail_text": getattr(tail, "text", None),
                "head_type": getattr(head, "entity_type", None),
                "tail_type": getattr(tail, "entity_type", None),
            }
    return index


def relation_ok(record: dict[str, Any]) -> bool:
    return record.get("gold_relation") == record.get("pred_relation")


def evidence_ok(record: dict[str, Any]) -> bool:
    return set(record.get("gold_evidence_sentence_ids", [])) == set(
        record.get("pred_evidence_sentence_ids", [])
    )


def novelty_present(record: dict[str, Any]) -> bool:
    return record.get("gold_novelty") is not None


def novelty_ok(record: dict[str, Any]) -> bool:
    return novelty_present(record) and record.get("gold_novelty") == record.get("pred_novelty")


def full_ok(record: dict[str, Any]) -> bool:
    return relation_ok(record) and evidence_ok(record) and novelty_ok(record)


def evidence_f1(records: list[dict[str, Any]]) -> float:
    true_positive = 0
    predicted_total = 0
    gold_total = 0
    for record in records:
        gold = set(record.get("gold_evidence_sentence_ids", []))
        pred = set(record.get("pred_evidence_sentence_ids", []))
        true_positive += len(gold & pred)
        predicted_total += len(pred)
        gold_total += len(gold)
    precision = true_positive / predicted_total if predicted_total else 0.0
    recall = true_positive / gold_total if gold_total else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def metrics(records: list[dict[str, Any]]) -> dict[str, float | int]:
    if not records:
        return {
            "n": 0,
            "relation_f1": 0.0,
            "relation_accuracy": 0.0,
            "evidence_f1": 0.0,
            "evidence_exact": 0.0,
            "novelty_macro_f1": 0.0,
            "novelty_accuracy": 0.0,
            "joint_relation_evidence": 0.0,
            "joint_full": 0.0,
        }

    novelty_records = [record for record in records if novelty_present(record)]
    return {
        "n": len(records),
        "relation_f1": float(
            f1_score(
                [record.get("gold_relation") for record in records],
                [record.get("pred_relation") for record in records],
                average="macro",
                zero_division=0,
            )
        ),
        "relation_accuracy": sum(int(relation_ok(record)) for record in records) / len(records),
        "evidence_f1": evidence_f1(records),
        "evidence_exact": sum(int(evidence_ok(record)) for record in records) / len(records),
        "novelty_macro_f1": float(
            f1_score(
                [record.get("gold_novelty") for record in novelty_records],
                [record.get("pred_novelty") for record in novelty_records],
                average="macro",
                zero_division=0,
            )
        )
        if novelty_records
        else 0.0,
        "novelty_accuracy": (
            sum(int(novelty_ok(record)) for record in novelty_records) / len(novelty_records)
            if novelty_records
            else 0.0
        ),
        "joint_relation_evidence": (
            sum(int(relation_ok(record) and evidence_ok(record)) for record in records) / len(records)
        ),
        "joint_full": (
            sum(int(full_ok(record)) for record in novelty_records) / len(novelty_records)
            if novelty_records
            else 0.0
        ),
    }


def count_bucket(count: int) -> str:
    if count <= 1:
        return "1"
    if count == 2:
        return "2"
    return ">=3"


def span_bucket(evidence_ids: list[int]) -> str:
    if not evidence_ids:
        return "none"
    span = max(evidence_ids) - min(evidence_ids) + 1
    if span == 1:
        return "1"
    if span <= 3:
        return "2-3"
    return ">=4"


def contiguity_bucket(evidence_ids: list[int]) -> str:
    if len(evidence_ids) <= 1:
        return "single"
    ordered = sorted(set(evidence_ids))
    expected = list(range(ordered[0], ordered[-1] + 1))
    return "contiguous" if ordered == expected else "dispersed"


def document_length_bucket(num_sentences: int | None) -> str:
    if num_sentences is None:
        return "unknown"
    if num_sentences <= 8:
        return "<=8"
    if num_sentences <= 16:
        return "9-16"
    return ">16"


def entity_cooccurrence_bucket(record: dict[str, Any], context: dict[str, Any] | None) -> str:
    if not context:
        return "unknown"
    sentences = context.get("sentences", [])
    head = str(record.get("head_text") or context.get("head_text") or "").lower()
    tail = str(record.get("tail_text") or context.get("tail_text") or "").lower()
    if not head or not tail:
        return "unknown"
    gold_ids = record.get("gold_evidence_sentence_ids", [])
    for index in gold_ids:
        if isinstance(index, int) and 0 <= index < len(sentences):
            sent = str(sentences[index]).lower()
            if head in sent and tail in sent:
                return "co-mentioned"
    return "not-co-mentioned"


def stratum_items(
    record: dict[str, Any],
    context: dict[str, Any] | None,
) -> list[tuple[str, str]]:
    evidence_ids = [int(idx) for idx in record.get("gold_evidence_sentence_ids", [])]
    entity_type_pair = "{}-{}".format(record.get("head_type"), record.get("tail_type"))
    if context and (context.get("head_type") or context.get("tail_type")):
        entity_type_pair = "{}-{}".format(context.get("head_type"), context.get("tail_type"))
    return [
        ("gold_evidence_count", count_bucket(len(evidence_ids))),
        ("gold_evidence_span", span_bucket(evidence_ids)),
        ("gold_evidence_contiguity", contiguity_bucket(evidence_ids)),
        ("entity_cooccurrence_in_gold_evidence", entity_cooccurrence_bucket(record, context)),
        ("document_length_sentences", document_length_bucket(context.get("num_sentences") if context else None)),
        ("novelty", str(record.get("gold_novelty"))),
        ("relation", str(record.get("gold_relation"))),
        ("entity_type_pair", entity_type_pair),
    ]


def analyze(
    named_predictions: list[tuple[str, Path]],
    context_index: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_name, path in named_predictions:
        records = load_jsonl(path)
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        buckets[("all", "all")].extend(records)
        for record in records:
            context = context_index.get(record_key(record))
            for dimension, bucket in stratum_items(record, context):
                buckets[(dimension, bucket)].append(record)
        for (dimension, bucket), bucket_records in sorted(buckets.items()):
            row = {
                "model": model_name,
                "dimension": dimension,
                "bucket": bucket,
                **metrics(bucket_records),
            }
            rows.append(row)
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "dimension",
        "bucket",
        "n",
        "relation_f1",
        "relation_accuracy",
        "evidence_f1",
        "evidence_exact",
        "novelty_macro_f1",
        "novelty_accuracy",
        "joint_relation_evidence",
        "joint_full",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def write_md(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected_dimensions = [
        "gold_evidence_count",
        "gold_evidence_span",
        "entity_cooccurrence_in_gold_evidence",
        "novelty",
    ]
    lines = ["# Difficulty-Stratified Analysis", ""]
    for dimension in selected_dimensions:
        lines.append(f"## {dimension}")
        lines.append("")
        lines.append("| Model | Bucket | n | Rel. F1 | Evidence F1 | Novelty F1 | Joint Full |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            if row["dimension"] != dimension:
                continue
            lines.append(
                "| {model} | {bucket} | {n} | {relation_f1:.4f} | {evidence_f1:.4f} | "
                "{novelty_macro_f1:.4f} | {joint_full:.4f} |".format(**row)
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    context_index = build_context_index(args.dataset, args.dataset_root, args.split)
    named_predictions = [(name, Path(path)) for name, path in args.prediction]
    rows = analyze(named_predictions, context_index)

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_csv(rows, Path(args.output_csv))
    write_md(rows, Path(args.output_md))
    print(json.dumps({"rows": len(rows), "output_json": str(output_json)}, indent=2))


if __name__ == "__main__":
    main()
