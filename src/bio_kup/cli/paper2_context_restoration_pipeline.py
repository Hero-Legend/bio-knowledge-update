from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from bio_kup.data import flatten_documents
from bio_kup.registry import build_dataset


RHETORICAL_PATTERNS = [
    r"\bobjective\b",
    r"\baim\b",
    r"\bpurpose\b",
    r"\bbackground\b",
    r"\bconclusion\b",
    r"\bconclusions\b",
    r"\bresults?\b",
    r"\bwe (show|demonstrate|report|found|observed)\b",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Phase-3 context restoration for curator-facing evidence.")
    parser.add_argument("--dataset", required=True, choices=["biored", "cdr"])
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--prediction",
        nargs=3,
        action="append",
        metavar=("MODEL", "SEED", "JSONL"),
        required=True,
        help="Prediction JSONL. Can be repeated across seeds.",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sorted_ints(values: Any) -> list[int]:
    if not values:
        return []
    return sorted({int(value) for value in values})


def pair_index(dataset_name: str, dataset_root: Path, split: str) -> dict[tuple[str, str], Any]:
    dataset = build_dataset(dataset_name, dataset_root / dataset_name)
    return {(pair.document_id, pair.pair_id): pair for pair in flatten_documents(dataset.load_split(split))}


def is_rhetorical_context(sentence: str) -> bool:
    lowered = sentence.lower()
    return any(re.search(pattern, lowered) for pattern in RHETORICAL_PATTERNS)


def restore_context(record: dict[str, Any], pair: Any, strategy: str) -> list[int]:
    anchors = set(sorted_ints(record.get("pred_evidence_sentence_ids")))
    restored = set(anchors)
    max_id = max(0, len(pair.sentences) - 1)

    if strategy == "anchors":
        return sorted(restored)

    if strategy in {"title", "phase3_light", "phase3_full"}:
        restored.add(0)

    if strategy in {"window", "phase3_light", "phase3_full"}:
        for idx in anchors:
            if idx - 1 >= 0:
                restored.add(idx - 1)
            if idx + 1 <= max_id:
                restored.add(idx + 1)

    if strategy in {"rhetorical", "phase3_full"}:
        for idx, sentence in enumerate(pair.sentences):
            if idx == 0 or idx == max_id or is_rhetorical_context(sentence):
                restored.add(idx)

    return sorted(idx for idx in restored if 0 <= idx <= max_id)


def evidence_f1(gold: set[int], pred: set[int]) -> float:
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    precision = len(gold & pred) / len(pred)
    recall = len(gold & pred) / len(gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def relation_ok(record: dict[str, Any]) -> bool:
    return record.get("gold_relation") == record.get("pred_relation")


def novelty_ok(record: dict[str, Any]) -> bool:
    if record.get("gold_novelty") is None:
        return True
    return record.get("gold_novelty") == record.get("pred_novelty")


def evaluate(rows: list[dict[str, Any]], index: dict[tuple[str, str], Any], strategy: str) -> dict[str, float | int]:
    evaluated = 0
    exact = 0
    strict_joint = 0
    missing_gold = 0
    coverage_values = []
    f1_values = []
    counts = []
    relation_correct = 0
    novelty_correct = 0

    for record in rows:
        key = (str(record.get("document_id")), str(record.get("pair_id")))
        pair = index.get(key)
        if pair is None:
            continue
        gold = set(sorted_ints(record.get("gold_evidence_sentence_ids")))
        pred = set(restore_context(record, pair, strategy))
        rel_ok = relation_ok(record)
        nov_ok = novelty_ok(record)
        evaluated += 1
        exact += int(gold == pred)
        strict_joint += int(rel_ok and nov_ok and gold == pred)
        missing_gold += int(bool(gold - pred))
        coverage_values.append(len(gold & pred) / len(gold) if gold else 1.0)
        f1_values.append(evidence_f1(gold, pred))
        counts.append(len(pred))
        relation_correct += int(rel_ok)
        novelty_correct += int(nov_ok)

    return {
        "n": evaluated,
        "relation_accuracy": relation_correct / evaluated if evaluated else 0.0,
        "novelty_accuracy": novelty_correct / evaluated if evaluated else 0.0,
        "package_exact_match": exact / evaluated if evaluated else 0.0,
        "package_f1": mean(f1_values) if f1_values else 0.0,
        "gold_coverage": mean(coverage_values) if coverage_values else 0.0,
        "missing_gold_rate": missing_gold / evaluated if evaluated else 0.0,
        "strict_joint_package_proxy": strict_joint / evaluated if evaluated else 0.0,
        "avg_package_sentences": mean(counts) if counts else 0.0,
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if key in {"model", "seed", "strategy"}:
                continue
            if isinstance(value, (int, float)):
                grouped[key].append(float(value))
    output: dict[str, float | int] = {}
    for key, values in grouped.items():
        output[key] = mean(values)
        output[f"{key}_std"] = pstdev(values) if len(values) > 1 else 0.0
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_value(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "model",
        "strategy",
        "package_f1",
        "gold_coverage",
        "missing_gold_rate",
        "strict_joint_package_proxy",
        "avg_package_sentences",
    ]
    lines = [
        "# Phase-3 Context Restoration Pipeline",
        "",
        "This analysis treats model-selected evidence as strict causal anchors and then restores curator-facing context.",
        "The package metrics should not replace strict evidence exact match; they measure whether the final presentation keeps enough gold context for human review.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(format_value(row.get(column, "")) for column in columns) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index = pair_index(args.dataset, Path(args.dataset_root), args.split)
    strategies = ["anchors", "title", "window", "rhetorical", "phase3_light", "phase3_full"]

    seed_rows = []
    for model, seed, prediction_path in args.prediction:
        rows = load_jsonl(Path(prediction_path))
        for strategy in strategies:
            seed_rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "strategy": strategy,
                    **evaluate(rows, index, strategy),
                }
            )

    aggregate_rows = []
    for model in sorted({row["model"] for row in seed_rows}):
        for strategy in strategies:
            subset = [row for row in seed_rows if row["model"] == model and row["strategy"] == strategy]
            aggregate_rows.append({"model": model, "strategy": strategy, **aggregate(subset)})

    write_csv(output_dir / "context_restoration_seed_metrics.csv", seed_rows)
    write_csv(output_dir / "context_restoration_aggregate_metrics.csv", aggregate_rows)
    (output_dir / "context_restoration_aggregate_metrics.json").write_text(
        json.dumps(aggregate_rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(output_dir / "context_restoration_summary.md", aggregate_rows)
    print(json.dumps(aggregate_rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
