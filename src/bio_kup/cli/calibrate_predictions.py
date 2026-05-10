from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from bio_kup.calibration import calibrate_relation_record, compute_metrics_from_jsonl
from bio_kup.cli.analyze_predictions import build_context_index, load_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply evidence-aware relation calibration to exported predictions.")
    parser.add_argument("--predictions", required=True, help="Path to dev_predictions.jsonl.")
    parser.add_argument("--dataset", required=True, choices=["biored", "ddi2013", "chemprot"])
    parser.add_argument("--dataset-root", required=True, help="Root folder containing dataset subfolders.")
    parser.add_argument("--split", default="dev", help="Dataset split used for the predictions.")
    parser.add_argument("--output", help="Optional JSON file for summary metrics.")
    parser.add_argument("--calibrated-predictions", help="Optional path for calibrated prediction jsonl.")
    parser.add_argument("--family-margin", type=float, default=0.12)
    parser.add_argument("--polarity-bias", type=float, default=0.04)
    parser.add_argument("--association-bias", type=float, default=0.04)
    return parser.parse_args()


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    prediction_path = Path(args.predictions)
    original_records = load_jsonl(prediction_path)
    context_index = build_context_index(args.dataset, args.dataset_root, args.split)

    calibrated_records: list[dict[str, Any]] = []
    changed_counter: Counter[tuple[str, str]] = Counter()

    for record in original_records:
        context = context_index.get((str(record.get("document_id")), str(record.get("pair_id"))))
        calibrated, decision = calibrate_relation_record(
            record=record,
            context=context,
            family_margin=args.family_margin,
            polarity_bias=args.polarity_bias,
            association_bias=args.association_bias,
        )
        calibrated_records.append(calibrated)
        if decision.changed:
            changed_counter[(decision.original_relation, decision.calibrated_relation)] += 1

    summary = {
        "original_metrics": compute_metrics_from_jsonl(original_records),
        "calibrated_metrics": compute_metrics_from_jsonl(calibrated_records),
        "changed_predictions": sum(changed_counter.values()),
        "change_breakdown": [
            {"from": source, "to": target, "count": count}
            for (source, target), count in changed_counter.most_common()
        ],
        "calibration_params": {
            "family_margin": args.family_margin,
            "polarity_bias": args.polarity_bias,
            "association_bias": args.association_bias,
        },
    }

    rendered = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    if args.calibrated_predictions:
        write_jsonl(Path(args.calibrated_predictions), calibrated_records)
    print(rendered)


if __name__ == "__main__":
    main()
