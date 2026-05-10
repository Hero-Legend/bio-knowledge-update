from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


METRICS = (
    "joint_full",
    "evidence_sufficiency_full",
    "evidence_necessity_full_drop",
    "distractor_full_accuracy",
    "evidence_utility_gain_full",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hierarchical paired bootstrap for Paper 2 using examples as bootstrap units."
    )
    parser.add_argument(
        "--comparison",
        nargs=3,
        action="append",
        metavar=("SEED", "BASELINE_UTILITY_JSONL", "PROPOSED_UTILITY_JSONL"),
        required=True,
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260427)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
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


def relation_ok(record: dict[str, Any]) -> bool:
    return record.get("gold_relation") == record.get("pred_relation")


def evidence_ok(record: dict[str, Any]) -> bool:
    return set(record.get("gold_evidence_sentence_ids", [])) == set(
        record.get("pred_evidence_sentence_ids", [])
    )


def novelty_ok(record: dict[str, Any]) -> bool:
    return record.get("gold_novelty") is not None and record.get("gold_novelty") == record.get("pred_novelty")


def full_ok(record: dict[str, Any]) -> bool:
    return relation_ok(record) and evidence_ok(record) and novelty_ok(record)


def full_accuracy(records: list[dict[str, Any]]) -> float:
    filtered = [record for record in records if record.get("gold_novelty") is not None]
    return sum(int(full_ok(record)) for record in filtered) / len(filtered) if filtered else 0.0


def view_records(records: list[dict[str, Any]], view: str) -> list[dict[str, Any]]:
    return [record[view] for record in records if record.get(view) is not None]


def metric_value(records: list[dict[str, Any]], metric: str) -> float:
    if metric == "joint_full":
        return full_accuracy([record["base"] for record in records])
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
    raise ValueError(metric)


def full_counts(records: list[dict[str, Any]]) -> tuple[int, int]:
    filtered = [record for record in records if record.get("gold_novelty") is not None]
    return sum(int(full_ok(record)) for record in filtered), len(filtered)


def safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def metric_parts(records: list[dict[str, Any]], metric: str) -> tuple[tuple[int, int], tuple[int, int] | None]:
    """Return numerator/denominator parts. Metrics with subtraction return two parts."""
    if metric == "joint_full":
        return full_counts([record["base"] for record in records]), None
    if metric == "evidence_sufficiency_full":
        return full_counts(view_records(records, "evidence_only")), None
    if metric == "evidence_necessity_full_drop":
        return full_counts([record["base"] for record in records]), full_counts(
            view_records(records, "evidence_dropped")
        )
    if metric == "distractor_full_accuracy":
        return full_counts(view_records(records, "distractor_only")), None
    if metric == "evidence_utility_gain_full":
        return full_counts(view_records(records, "evidence_only")), full_counts(
            view_records(records, "distractor_only")
        )
    raise ValueError(metric)


def value_from_parts(part_a: tuple[int, int], part_b: tuple[int, int] | None) -> float:
    value = safe_ratio(*part_a)
    if part_b is not None:
        value -= safe_ratio(*part_b)
    return value


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return ordered[int(pos)]
    weight = pos - low
    return (ordered[low] * (1 - weight)) + (ordered[high] * weight)


def align_by_example(comparisons: list[tuple[str, str, str]]) -> dict[tuple[str, str], dict[str, list[dict[str, Any]]]]:
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"baseline": [], "proposed": []}
    )
    for _seed, baseline_path, proposed_path in comparisons:
        baseline = {record_key(row): row for row in load_jsonl(Path(baseline_path))}
        proposed = {record_key(row): row for row in load_jsonl(Path(proposed_path))}
        for key in sorted(set(baseline) & set(proposed)):
            grouped[key]["baseline"].append(baseline[key])
            grouped[key]["proposed"].append(proposed[key])
    return dict(grouped)


def flatten_sample(
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]],
    keys: list[tuple[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline: list[dict[str, Any]] = []
    proposed: list[dict[str, Any]] = []
    for key in keys:
        baseline.extend(grouped[key]["baseline"])
        proposed.extend(grouped[key]["proposed"])
    return baseline, proposed


def grouped_metric_parts(
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]],
) -> dict[str, dict[tuple[str, str], dict[str, tuple[tuple[int, int], tuple[int, int] | None]]]]:
    out: dict[str, dict[tuple[str, str], dict[str, tuple[tuple[int, int], tuple[int, int] | None]]]] = {
        "baseline": {},
        "proposed": {},
    }
    for key, records in grouped.items():
        for side in ("baseline", "proposed"):
            out[side][key] = {metric: metric_parts(records[side], metric) for metric in METRICS}
    return out


def combine_parts(
    parts: dict[tuple[str, str], dict[str, tuple[tuple[int, int], tuple[int, int] | None]]],
    keys: list[tuple[str, str]],
    metric: str,
) -> tuple[tuple[int, int], tuple[int, int] | None]:
    a_num = 0
    a_den = 0
    b_num = 0
    b_den = 0
    has_b = False
    for key in keys:
        part_a, part_b = parts[key][metric]
        a_num += part_a[0]
        a_den += part_a[1]
        if part_b is not None:
            has_b = True
            b_num += part_b[0]
            b_den += part_b[1]
    return (a_num, a_den), ((b_num, b_den) if has_b else None)


def bootstrap_metric(
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]],
    precomputed: dict[str, dict[tuple[str, str], dict[str, tuple[tuple[int, int], tuple[int, int] | None]]]],
    metric: str,
    samples: int,
    rng: random.Random,
) -> dict[str, float]:
    keys = sorted(grouped)
    observed_baseline = value_from_parts(*combine_parts(precomputed["baseline"], keys, metric))
    observed_proposed = value_from_parts(*combine_parts(precomputed["proposed"], keys, metric))
    observed_delta = observed_proposed - observed_baseline

    deltas: list[float] = []
    for _ in range(samples):
        sampled_keys = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        baseline_value = value_from_parts(*combine_parts(precomputed["baseline"], sampled_keys, metric))
        proposed_value = value_from_parts(*combine_parts(precomputed["proposed"], sampled_keys, metric))
        deltas.append(proposed_value - baseline_value)

    le_zero = sum(delta <= 0 for delta in deltas) / samples
    ge_zero = sum(delta >= 0 for delta in deltas) / samples
    return {
        "baseline": observed_baseline,
        "proposed": observed_proposed,
        "delta": observed_delta,
        "ci_low": percentile(deltas, 0.025),
        "ci_high": percentile(deltas, 0.975),
        "p_two_sided": min(1.0, 2.0 * min(le_zero, ge_zero)),
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Paper 2 Hierarchical Bootstrap",
        "",
        "Bootstrap unit: unique `(document_id, pair_id)` example. Each sampled example carries all available seed records.",
        "",
        f"- examples: `{result['example_units']}`",
        f"- seed-example records: `{result['seed_example_records']}`",
        f"- bootstrap samples: `{result['bootstrap_samples']}`",
        "",
        "| metric | baseline | utility-aware | delta | 95% CI | p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for metric, stats in result["metrics"].items():
        lines.append(
            "| {metric} | {baseline:.4f} | {proposed:.4f} | {delta:+.4f} | "
            "[{ci_low:+.4f}, {ci_high:+.4f}] | {p:.4f} |".format(
                metric=metric,
                baseline=stats["baseline"],
                proposed=stats["proposed"],
                delta=stats["delta"],
                ci_low=stats["ci_low"],
                ci_high=stats["ci_high"],
                p=stats["p_two_sided"],
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    grouped = align_by_example(args.comparison)
    precomputed = grouped_metric_parts(grouped)
    seed_example_records = sum(len(value["baseline"]) for value in grouped.values())
    result = {
        "example_units": len(grouped),
        "seed_example_records": seed_example_records,
        "bootstrap_samples": args.bootstrap_samples,
        "metrics": {
            metric: bootstrap_metric(grouped, precomputed, metric, args.bootstrap_samples, rng)
            for metric in METRICS
        },
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.output_md).write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
