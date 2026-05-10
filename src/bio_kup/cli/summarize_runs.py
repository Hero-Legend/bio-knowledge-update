from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_METRICS = [
    "relation_f1",
    "evidence_f1",
    "novelty_macro_f1",
    "joint_relation_evidence",
    "joint_full",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize experiment output folders.")
    parser.add_argument("--outputs-root", required=True, help="Root directory containing experiment output folders.")
    parser.add_argument("--pattern", default="*", help="Glob pattern for experiment folders.")
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS, help="Metrics to include in the summary.")
    parser.add_argument("--output", help="Optional path to save the summary json.")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def summarize_run(run_dir: Path, metrics: list[str]) -> dict[str, Any] | None:
    metrics_path = run_dir / "best_metrics.json"
    history_path = run_dir / "training_history.json"
    config_path = run_dir / "resolved_config.json"
    if not metrics_path.exists():
        return None

    best_metrics = load_json(metrics_path)
    history = load_json(history_path) if history_path.exists() else []
    resolved_config = load_json(config_path) if config_path.exists() else {}

    row = {
        "run_dir": str(run_dir),
        "experiment_name": resolved_config.get("experiment", {}).get("name", run_dir.name),
        "model_type": resolved_config.get("model", {}).get("type"),
        "encoder_name": resolved_config.get("model", {}).get("encoder_name"),
        "epochs_ran": len(history),
    }
    for metric in metrics:
        row[metric] = best_metrics.get(metric)
    return row


def main() -> None:
    args = parse_args()
    outputs_root = Path(args.outputs_root)
    summaries = []
    for run_dir in sorted(path for path in outputs_root.glob(args.pattern) if path.is_dir()):
        summary = summarize_run(run_dir, args.metrics)
        if summary is not None:
            summaries.append(summary)

    rendered = json.dumps(summaries, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
