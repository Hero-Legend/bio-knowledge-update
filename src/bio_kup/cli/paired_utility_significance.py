from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


DEFAULT_METRICS = (
    "evidence_sufficiency_full",
    "evidence_necessity_full_drop",
    "distractor_full_accuracy",
    "evidence_utility_gain_full",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired bootstrap tests over exported utility-view prediction JSONL files."
    )
    parser.add_argument(
        "--comparison",
        nargs=3,
        action="append",
        metavar=("NAME", "BASELINE_UTILITY_JSONL", "PROPOSED_UTILITY_JSONL"),
        required=True,
        help="Named comparison. Can be repeated.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pooled-name", help="Optional pooled comparison name.")
    parser.add_argument("--output-json", help="Optional JSON output path.")
    parser.add_argument("--output-md", help="Optional Markdown output path.")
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
    base = record["base"]
    return str(base.get("document_id")), str(base.get("pair_id"))


def align_records(
    baseline_path: Path,
    proposed_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline = {record_key(record): record for record in load_jsonl(baseline_path)}
    proposed = {record_key(record): record for record in load_jsonl(proposed_path)}
    common_keys = sorted(set(baseline) & set(proposed))
    if not common_keys:
        raise ValueError(f"No overlapping prediction keys between {baseline_path} and {proposed_path}")
    return [baseline[key] for key in common_keys], [proposed[key] for key in common_keys]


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


def full_accuracy(records: list[dict[str, Any]]) -> float:
    filtered = [record for record in records if novelty_present(record)]
    return sum(int(full_ok(record)) for record in filtered) / len(filtered) if filtered else 0.0


def view_records(records: list[dict[str, Any]], view: str) -> list[dict[str, Any]]:
    return [record[view] for record in records if record.get(view) is not None]


def metric_value(records: list[dict[str, Any]], metric: str) -> float:
    if not records:
        return 0.0
    if metric == "evidence_sufficiency_full":
        return full_accuracy(view_records(records, "evidence_only"))
    if metric == "evidence_necessity_full_drop":
        return full_accuracy([record["base"] for record in records]) - full_accuracy(
            view_records(records, "evidence_dropped")
        )
    if metric == "distractor_full_accuracy":
        return full_accuracy(view_records(records, "distractor_only"))
    if metric == "evidence_utility_gain_full":
        return full_accuracy(view_records(records, "evidence_only")) - full_accuracy(
            view_records(records, "distractor_only")
        )
    raise ValueError(f"Unsupported metric: {metric}")


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_bootstrap(
    baseline: list[dict[str, Any]],
    proposed: list[dict[str, Any]],
    metric: str,
    samples: int,
    rng: random.Random,
) -> dict[str, float]:
    n = len(baseline)
    observed_baseline = metric_value(baseline, metric)
    observed_proposed = metric_value(proposed, metric)
    observed_delta = observed_proposed - observed_baseline
    deltas: list[float] = []
    for _ in range(samples):
        indices = [rng.randrange(n) for _ in range(n)]
        sampled_baseline = [baseline[index] for index in indices]
        sampled_proposed = [proposed[index] for index in indices]
        deltas.append(metric_value(sampled_proposed, metric) - metric_value(sampled_baseline, metric))
    less_or_equal_zero = sum(delta <= 0 for delta in deltas) / samples
    greater_or_equal_zero = sum(delta >= 0 for delta in deltas) / samples
    return {
        "baseline": observed_baseline,
        "proposed": observed_proposed,
        "delta": observed_delta,
        "ci_low": percentile(deltas, 0.025),
        "ci_high": percentile(deltas, 0.975),
        "bootstrap_p_two_sided": min(1.0, 2.0 * min(less_or_equal_zero, greater_or_equal_zero)),
    }


def run_comparison_records(
    name: str,
    baseline: list[dict[str, Any]],
    proposed: list[dict[str, Any]],
    samples: int,
    rng: random.Random,
    baseline_path: str | None = None,
    proposed_path: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "baseline_path": baseline_path,
        "proposed_path": proposed_path,
        "paired_examples": len(baseline),
        "bootstrap": {
            metric: paired_bootstrap(baseline, proposed, metric, samples, rng)
            for metric in DEFAULT_METRICS
        },
    }


def render_markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Paired Utility Significance Results",
        "",
        "| comparison | metric | baseline | proposed | delta | 95% CI | p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        for metric, stats in result["bootstrap"].items():
            lines.append(
                "| {name} | {metric} | {baseline:.4f} | {proposed:.4f} | {delta:+.4f} | "
                "[{ci_low:+.4f}, {ci_high:+.4f}] | {p:.4f} |".format(
                    name=result["name"],
                    metric=metric,
                    baseline=stats["baseline"],
                    proposed=stats["proposed"],
                    delta=stats["delta"],
                    ci_low=stats["ci_low"],
                    ci_high=stats["ci_high"],
                    p=stats["bootstrap_p_two_sided"],
                )
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    results = []
    pooled_baseline: list[dict[str, Any]] = []
    pooled_proposed: list[dict[str, Any]] = []
    for name, baseline_path, proposed_path in args.comparison:
        baseline, proposed = align_records(Path(baseline_path), Path(proposed_path))
        results.append(
            run_comparison_records(
                name=name,
                baseline=baseline,
                proposed=proposed,
                samples=args.bootstrap_samples,
                rng=rng,
                baseline_path=baseline_path,
                proposed_path=proposed_path,
            )
        )
        pooled_baseline.extend(baseline)
        pooled_proposed.extend(proposed)
    if args.pooled_name and len(args.comparison) > 1:
        results.append(
            run_comparison_records(
                name=args.pooled_name,
                baseline=pooled_baseline,
                proposed=pooled_proposed,
                samples=args.bootstrap_samples,
                rng=rng,
                baseline_path=";".join(comparison[1] for comparison in args.comparison),
                proposed_path=";".join(comparison[2] for comparison in args.comparison),
            )
        )

    rendered_json = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output_json:
        Path(args.output_json).write_text(rendered_json, encoding="utf-8")
    if args.output_md:
        Path(args.output_md).write_text(render_markdown(results), encoding="utf-8")
    print(rendered_json)


if __name__ == "__main__":
    main()
