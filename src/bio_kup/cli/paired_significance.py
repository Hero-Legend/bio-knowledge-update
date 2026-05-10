from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from sklearn.metrics import f1_score


DEFAULT_METRICS = (
    "relation_f1",
    "evidence_f1",
    "novelty_macro_f1",
    "joint_full",
    "relation_accuracy",
    "evidence_exact",
    "novelty_accuracy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired significance tests over exported prediction JSONL files."
    )
    parser.add_argument(
        "--comparison",
        nargs=3,
        action="append",
        metavar=("NAME", "BASELINE_JSONL", "PROPOSED_JSONL"),
        required=True,
        help="Named comparison. Can be repeated.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10000,
        help="Number of paired bootstrap resamples.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap resampling.")
    parser.add_argument(
        "--pooled-name",
        help="Optional name for an additional pooled comparison across all provided comparisons.",
    )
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
    return str(record.get("document_id")), str(record.get("pair_id"))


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


def metric_value(records: list[dict[str, Any]], metric: str) -> float:
    if not records:
        return 0.0
    if metric == "relation_f1":
        return float(
            f1_score(
                [record.get("gold_relation") for record in records],
                [record.get("pred_relation") for record in records],
                average="macro",
                zero_division=0,
            )
        )
    if metric == "evidence_f1":
        return float(evidence_f1(records))
    if metric == "novelty_macro_f1":
        filtered = [record for record in records if novelty_present(record)]
        if not filtered:
            return 0.0
        return float(
            f1_score(
                [record.get("gold_novelty") for record in filtered],
                [record.get("pred_novelty") for record in filtered],
                average="macro",
                zero_division=0,
            )
        )
    if metric == "joint_full":
        filtered = [record for record in records if novelty_present(record)]
        return sum(int(full_ok(record)) for record in filtered) / len(filtered) if filtered else 0.0
    if metric == "relation_accuracy":
        return sum(int(relation_ok(record)) for record in records) / len(records)
    if metric == "evidence_exact":
        return sum(int(evidence_ok(record)) for record in records) / len(records)
    if metric == "novelty_accuracy":
        filtered = [record for record in records if novelty_present(record)]
        return sum(int(novelty_ok(record)) for record in filtered) / len(filtered) if filtered else 0.0
    raise ValueError(f"Unsupported metric: {metric}")


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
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
    p_two_sided = min(1.0, 2.0 * min(less_or_equal_zero, greater_or_equal_zero))
    return {
        "baseline": observed_baseline,
        "proposed": observed_proposed,
        "delta": observed_delta,
        "ci_low": percentile(deltas, 0.025),
        "ci_high": percentile(deltas, 0.975),
        "bootstrap_p_two_sided": p_two_sided,
    }


def log_binomial_probability(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)


def exact_mcnemar_p_value(baseline_worse: int, proposed_worse: int) -> float:
    n = baseline_worse + proposed_worse
    if n == 0:
        return 1.0
    tail = min(baseline_worse, proposed_worse)
    log_probs = [log_binomial_probability(n, k) for k in range(tail + 1)]
    max_log = max(log_probs)
    one_tail = math.exp(max_log) * sum(math.exp(log_prob - max_log) for log_prob in log_probs)
    return min(1.0, 2.0 * one_tail)


def correctness_vector(records: list[dict[str, Any]], metric: str) -> list[bool]:
    if metric == "relation_accuracy":
        return [relation_ok(record) for record in records]
    if metric == "evidence_exact":
        return [evidence_ok(record) for record in records]
    if metric == "novelty_accuracy":
        return [novelty_ok(record) for record in records if novelty_present(record)]
    if metric == "joint_full":
        return [full_ok(record) for record in records if novelty_present(record)]
    raise ValueError(f"McNemar-style test is not defined for {metric}")


def mcnemar_test(
    baseline: list[dict[str, Any]],
    proposed: list[dict[str, Any]],
    metric: str,
) -> dict[str, float | int]:
    baseline_correct = correctness_vector(baseline, metric)
    proposed_correct = correctness_vector(proposed, metric)
    if len(baseline_correct) != len(proposed_correct):
        raise ValueError(f"Correctness vectors are misaligned for {metric}")
    baseline_only = 0
    proposed_only = 0
    both_correct = 0
    both_wrong = 0
    for base_ok, prop_ok in zip(baseline_correct, proposed_correct, strict=True):
        both_correct += int(base_ok and prop_ok)
        both_wrong += int((not base_ok) and (not prop_ok))
        baseline_only += int(base_ok and not prop_ok)
        proposed_only += int((not base_ok) and prop_ok)
    return {
        "n": len(baseline_correct),
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "baseline_only_correct": baseline_only,
        "proposed_only_correct": proposed_only,
        "exact_p_two_sided": exact_mcnemar_p_value(proposed_only, baseline_only),
    }


def run_comparison(
    name: str,
    baseline_path: Path,
    proposed_path: Path,
    samples: int,
    rng: random.Random,
) -> dict[str, Any]:
    baseline, proposed = align_records(baseline_path, proposed_path)
    return run_comparison_records(
        name=name,
        baseline=baseline,
        proposed=proposed,
        samples=samples,
        rng=rng,
        baseline_path=str(baseline_path),
        proposed_path=str(proposed_path),
    )


def run_comparison_records(
    name: str,
    baseline: list[dict[str, Any]],
    proposed: list[dict[str, Any]],
    samples: int,
    rng: random.Random,
    baseline_path: str | None = None,
    proposed_path: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": name,
        "baseline_path": baseline_path,
        "proposed_path": proposed_path,
        "paired_examples": len(baseline),
        "bootstrap": {},
        "mcnemar": {},
    }
    for metric in DEFAULT_METRICS:
        result["bootstrap"][metric] = paired_bootstrap(baseline, proposed, metric, samples, rng)
    for metric in ("relation_accuracy", "evidence_exact", "novelty_accuracy", "joint_full"):
        result["mcnemar"][metric] = mcnemar_test(baseline, proposed, metric)
    return result


def render_markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Paired Significance Results",
        "",
        "## Bootstrap Metric Deltas",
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
    lines.extend(
        [
            "",
            "## McNemar-Style Exact Tests",
            "",
            "| comparison | metric | baseline only | proposed only | both correct | both wrong | p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for result in results:
        for metric, stats in result["mcnemar"].items():
            lines.append(
                "| {name} | {metric} | {baseline_only} | {proposed_only} | {both_correct} | "
                "{both_wrong} | {p:.4f} |".format(
                    name=result["name"],
                    metric=metric,
                    baseline_only=stats["baseline_only_correct"],
                    proposed_only=stats["proposed_only_correct"],
                    both_correct=stats["both_correct"],
                    both_wrong=stats["both_wrong"],
                    p=stats["exact_p_two_sided"],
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
