from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate post-hoc context-expanded evidence packaging baselines for Paper 2."
    )
    parser.add_argument(
        "--prediction",
        nargs=3,
        action="append",
        metavar=("MODEL", "SEED", "JSONL"),
        required=True,
        help="Base prediction JSONL. Can be repeated.",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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


def max_sentence_id(record: dict[str, Any]) -> int:
    scores = record.get("evidence_scores") or {}
    ids = [int(key) for key in scores]
    evidence_ids = sorted_ints(record.get("gold_evidence_sentence_ids")) + sorted_ints(
        record.get("pred_evidence_sentence_ids")
    )
    ids.extend(evidence_ids)
    return max(ids) if ids else 0


def expand_evidence(record: dict[str, Any], strategy: str) -> list[int]:
    pred = sorted_ints(record.get("pred_evidence_sentence_ids"))
    max_id = max_sentence_id(record)
    expanded = set(pred)

    if strategy in {"title", "title_adjacent"}:
        expanded.add(0)

    if strategy in {"adjacent", "title_adjacent"}:
        for idx in pred:
            if idx - 1 >= 0:
                expanded.add(idx - 1)
            expanded.add(idx)
            if idx + 1 <= max_id:
                expanded.add(idx + 1)

    return sorted(expanded)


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
    return record.get("gold_novelty") == record.get("pred_novelty")


def evaluate_rows(rows: list[dict[str, Any]], strategy: str) -> dict[str, float | int]:
    n = len(rows)
    if not n:
        return {
            "n": 0,
            "relation_accuracy": 0.0,
            "novelty_accuracy": 0.0,
            "evidence_exact": 0.0,
            "evidence_f1": 0.0,
            "gold_evidence_coverage": 0.0,
            "missing_gold_rate": 0.0,
            "joint_full_proxy": 0.0,
            "avg_evidence_count": 0.0,
        }

    relation_correct = 0
    novelty_correct = 0
    evidence_exact_count = 0
    joint_full = 0
    f1_values: list[float] = []
    coverage_values: list[float] = []
    missing_gold_cases = 0
    evidence_counts: list[int] = []

    for record in rows:
        gold = set(sorted_ints(record.get("gold_evidence_sentence_ids")))
        pred = set(expand_evidence(record, strategy))
        rel_ok = relation_ok(record)
        nov_ok = novelty_ok(record)
        ev_exact = gold == pred

        relation_correct += int(rel_ok)
        novelty_correct += int(nov_ok)
        evidence_exact_count += int(ev_exact)
        joint_full += int(rel_ok and nov_ok and ev_exact)
        f1_values.append(evidence_f1(gold, pred))
        coverage_values.append(len(gold & pred) / len(gold) if gold else 1.0)
        missing_gold_cases += int(bool(gold - pred))
        evidence_counts.append(len(pred))

    return {
        "n": n,
        "relation_accuracy": relation_correct / n,
        "novelty_accuracy": novelty_correct / n,
        "evidence_exact": evidence_exact_count / n,
        "evidence_f1": mean(f1_values),
        "gold_evidence_coverage": mean(coverage_values),
        "missing_gold_rate": missing_gold_cases / n,
        "joint_full_proxy": joint_full / n,
        "avg_evidence_count": mean(evidence_counts),
    }


def aggregate(seed_rows: list[dict[str, Any]]) -> dict[str, float | int]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in seed_rows:
        for key, value in row.items():
            if key in {"model", "strategy"}:
                continue
            if key == "n":
                grouped[key].append(float(value))
            elif isinstance(value, (int, float)):
                grouped[key].append(float(value))

    out: dict[str, float | int] = {}
    for key, values in grouped.items():
        out[key] = mean(values)
        out[f"{key}_std"] = pstdev(values) if len(values) > 1 else 0.0
    return out


def format_float(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(path: Path, aggregate_rows: list[dict[str, Any]]) -> None:
    metric_cols = [
        "model",
        "strategy",
        "evidence_exact",
        "evidence_f1",
        "gold_evidence_coverage",
        "missing_gold_rate",
        "joint_full_proxy",
        "avg_evidence_count",
    ]
    lines = [
        "# Paper 2 Context-Expanded Evidence Packaging Baseline",
        "",
        "This post-hoc analysis expands already selected evidence sentences with simple context packaging rules.",
        "Relation and novelty predictions are unchanged; therefore the strict joint value is a packaging proxy rather than a rerun of the full counterfactual utility model.",
        "",
        "| " + " | ".join(metric_cols) + " |",
        "| " + " | ".join(["---"] * len(metric_cols)) + " |",
    ]
    for row in aggregate_rows:
        lines.append("| " + " | ".join(format_float(row.get(col, "")) for col in metric_cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    strategies = ["original", "title", "adjacent", "title_adjacent"]
    seed_rows: list[dict[str, Any]] = []
    for model, seed, jsonl_path in args.prediction:
        rows = load_jsonl(Path(jsonl_path))
        for strategy in strategies:
            metrics = evaluate_rows(rows, strategy)
            seed_rows.append({"model": model, "seed": seed, "strategy": strategy, **metrics})

    aggregate_rows: list[dict[str, Any]] = []
    for model in sorted({row["model"] for row in seed_rows}):
        for strategy in strategies:
            subset = [row for row in seed_rows if row["model"] == model and row["strategy"] == strategy]
            aggregate_rows.append({"model": model, "strategy": strategy, **aggregate(subset)})

    seed_csv = output_dir / "context_packaging_seed_metrics.csv"
    aggregate_csv = output_dir / "context_packaging_aggregate_metrics.csv"
    with seed_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(seed_rows[0]))
        writer.writeheader()
        writer.writerows(seed_rows)
    with aggregate_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    (output_dir / "context_packaging_aggregate_metrics.json").write_text(
        json.dumps(aggregate_rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_markdown(output_dir / "context_packaging_summary.md", aggregate_rows)


if __name__ == "__main__":
    main()
