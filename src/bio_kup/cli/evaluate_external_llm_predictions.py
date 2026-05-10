from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from statistics import mean
from pathlib import Path
from typing import Any

from bio_kup.data import flatten_documents
from bio_kup.metrics import PredictionRecord, evidence_metrics, joint_metrics, novelty_metrics, relation_metrics
from bio_kup.registry import build_dataset
from bio_kup.schemas import CandidatePair, ModelOutput, PairExample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate external LLM prediction files against BioKUP datasets.")
    parser.add_argument("--dataset", required=True, choices=["biored", "cdr", "ddi2013", "gda", "chemprot"])
    parser.add_argument("--dataset-root", required=True, help="Root folder containing dataset subfolders.")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--predictions", required=True, help="External prediction file (.jsonl, .json, .csv).")
    parser.add_argument(
        "--phase",
        required=True,
        choices=["relation_only", "joint_task"],
        help="Evaluation phase matching the exported input file.",
    )
    parser.add_argument("--output", help="Optional metrics json output path.")
    parser.add_argument("--detailed-output", help="Optional detailed per-example jsonl output path.")
    return parser.parse_args()


def load_prediction_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return raw
        raise ValueError("JSON predictions file must contain a list of records.")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported prediction file format: {path.suffix}")


def parse_sentence_ids(value: Any) -> list[int]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [int(item) for item in value]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [int(item) for item in parsed]
        return [int(part.strip()) for part in stripped.split(",") if part.strip()]
    raise ValueError(f"Unsupported sentence-id format: {value!r}")


def parse_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def build_gold_index(dataset_name: str, dataset_root: Path, split: str) -> dict[tuple[str, str], PairExample]:
    dataset = build_dataset(dataset_name, dataset_root / dataset_name)
    documents = dataset.load_split(split)
    pairs = flatten_documents(documents)
    return {(pair.document_id, pair.pair_id): pair for pair in pairs}


def pair_to_candidate(pair: PairExample) -> CandidatePair:
    return CandidatePair(
        head_id=pair.head_id,
        tail_id=pair.tail_id,
        relation_label=pair.relation_label,
        evidence_sentence_ids=list(pair.evidence_sentence_ids),
        novelty_label=pair.novelty_label,
    )


def row_to_prediction(
    row: dict[str, Any],
    gold_pair: PairExample,
    phase: str,
) -> ModelOutput:
    relation_label = str(row.get("pred_relation", "")).strip()
    novelty_label = parse_optional_str(row.get("pred_novelty"))
    evidence_sentence_ids = parse_sentence_ids(row.get("pred_evidence_sentence_ids"))

    if phase == "relation_only":
        novelty_label = gold_pair.novelty_label
        evidence_sentence_ids = []

    return ModelOutput(
        relation_label=relation_label,
        evidence_sentence_ids=evidence_sentence_ids,
        novelty_label=novelty_label,
    )


def write_detailed_output(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def false_discovery_metrics(records: list[PredictionRecord]) -> dict[str, float]:
    true_discoveries = 0
    false_discoveries = 0
    predicted_positive = 0
    gold_positive = 0

    for record in records:
        gold_positive_flag = record.gold.relation_label.lower() not in {"none", "no_relation", "no-relation"}
        pred_positive_flag = record.pred.relation_label.lower() not in {"none", "no_relation", "no-relation", ""}
        gold_positive += int(gold_positive_flag)
        predicted_positive += int(pred_positive_flag)
        if not pred_positive_flag:
            continue
        if record.gold.relation_label == record.pred.relation_label:
            true_discoveries += 1
        else:
            false_discoveries += 1

    denominator = true_discoveries + false_discoveries
    false_discovery_rate = false_discoveries / denominator if denominator else 0.0
    predicted_positive_rate = predicted_positive / len(records) if records else 0.0
    gold_positive_rate = gold_positive / len(records) if records else 0.0
    return {
        "true_discoveries": float(true_discoveries),
        "false_discoveries": float(false_discoveries),
        "predicted_positive_count": float(predicted_positive),
        "gold_positive_count": float(gold_positive),
        "false_discovery_rate": float(false_discovery_rate),
        "positive_precision": float(1.0 - false_discovery_rate if denominator else 0.0),
        "predicted_positive_rate": float(predicted_positive_rate),
        "gold_positive_rate": float(gold_positive_rate),
    }


def latency_metrics(prediction_rows: list[dict[str, Any]]) -> dict[str, float]:
    latencies = []
    for row in prediction_rows:
        try:
            latencies.append(float(row["latency_seconds"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not latencies:
        return {}
    latencies = sorted(latencies)
    p95_index = min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))
    return {
        "mean_latency_seconds": float(mean(latencies)),
        "p95_latency_seconds": float(latencies[p95_index]),
        "total_latency_seconds": float(sum(latencies)),
    }


def main() -> None:
    args = parse_args()
    gold_index = build_gold_index(args.dataset, Path(args.dataset_root), args.split)
    prediction_rows = load_prediction_rows(Path(args.predictions))

    records: list[PredictionRecord] = []
    detailed_rows: list[dict[str, Any]] = []
    stats = Counter()

    for row in prediction_rows:
        document_id = str(row.get("document_id", "")).strip()
        pair_id = str(row.get("pair_id", "")).strip()
        key = (document_id, pair_id)
        gold_pair = gold_index.get(key)

        if gold_pair is None:
            stats["missing_gold_match"] += 1
            continue

        try:
            prediction = row_to_prediction(row, gold_pair, args.phase)
        except Exception:
            stats["parse_error"] += 1
            continue

        if not prediction.relation_label:
            stats["missing_relation_label"] += 1
            continue

        stats["loaded_predictions"] += 1
        gold_candidate = pair_to_candidate(gold_pair)
        record = PredictionRecord(
            gold=gold_candidate,
            pred=prediction,
            document_id=gold_pair.document_id,
            pair_id=gold_pair.pair_id,
            dataset_name=gold_pair.dataset_name,
            head_text=gold_pair.head_text,
            tail_text=gold_pair.tail_text,
            head_type=gold_pair.head_type,
            tail_type=gold_pair.tail_type,
        )
        records.append(record)
        detailed_rows.append(
            {
                "document_id": gold_pair.document_id,
                "pair_id": gold_pair.pair_id,
                "head_text": gold_pair.head_text,
                "tail_text": gold_pair.tail_text,
                "gold_relation": gold_pair.relation_label,
                "pred_relation": prediction.relation_label,
                "gold_evidence_sentence_ids": gold_pair.evidence_sentence_ids,
                "pred_evidence_sentence_ids": prediction.evidence_sentence_ids,
                "gold_novelty": gold_pair.novelty_label,
                "pred_novelty": prediction.novelty_label,
            }
        )

    metrics: dict[str, Any] = {
        "dataset": args.dataset,
        "split": args.split,
        "phase": args.phase,
        "prediction_file": str(Path(args.predictions).resolve()),
        "num_gold_pairs": len(gold_index),
        "num_prediction_rows": len(prediction_rows),
        "num_evaluated_records": len(records),
        "load_stats": dict(stats),
    }
    metrics.update(relation_metrics(records))
    metrics.update(false_discovery_metrics(records))
    metrics.update(latency_metrics(prediction_rows))

    if args.phase == "joint_task":
        metrics.update(evidence_metrics(records))
        metrics.update(novelty_metrics(records))
        metrics.update(joint_metrics(records))

    rendered = json.dumps(metrics, indent=2, ensure_ascii=False)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    if args.detailed_output:
        write_detailed_output(Path(args.detailed_output), detailed_rows)
    print(rendered)


if __name__ == "__main__":
    main()
