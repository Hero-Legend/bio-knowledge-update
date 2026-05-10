"""Analyze completed context-expanded evidence packaging review sheets."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


SCORE_FIELDS = [
    "sufficiency_1_5",
    "context_adequacy_1_5",
    "biomedical_plausibility_1_5",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze context-expanded expert evidence review scores.")
    parser.add_argument("--completed-review-csv", action="append", required=True)
    parser.add_argument("--answer-key-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def exact_two_sided_binomial_p(successes: int, trials: int, p: float = 0.5) -> float | None:
    if trials <= 0:
        return None
    observed = math.comb(trials, successes) * (p**successes) * ((1 - p) ** (trials - successes))
    total = 0.0
    for k in range(trials + 1):
        prob = math.comb(trials, k) * (p**k) * ((1 - p) ** (trials - k))
        if prob <= observed + 1e-15:
            total += prob
    return min(1.0, total)


def normalize_preference(raw_preference: str, key: dict[str, str]) -> str | None:
    preference = str(raw_preference).strip().lower()
    if not preference:
        return None
    if preference in {"a better", "a", "set a", "evidence a"}:
        return key.get("A_source", "")
    if preference in {"b better", "b", "set b", "evidence b"}:
        return key.get("B_source", "")
    if preference in {"tie", "both", "equal"}:
        return "tie"
    if preference in {"neither sufficient", "neither", "none"}:
        return "neither"
    return "unparsed"


def source_family(source: str) -> str:
    if source.startswith("utility"):
        return "utility"
    if source.startswith("baseline"):
        return "baseline"
    return source or "unknown"


def summarize_scores(review_rows: list[dict[str, str]], key_by_case: dict[str, dict[str, str]]) -> dict[str, Any]:
    by_source: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_comparison_source: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    missing_key_rows = 0

    for row in review_rows:
        key = key_by_case.get(row.get("review_case_id", ""))
        if not key:
            missing_key_rows += 1
            continue
        comparison = key.get("comparison", "")
        for side in ["A", "B"]:
            source = key.get(f"{side}_source", "")
            if not source:
                continue
            for score_name in SCORE_FIELDS:
                value = to_float(row.get(f"{side}_{score_name}"))
                if value is not None:
                    by_source[source][score_name].append(value)
                    by_comparison_source[comparison][source][score_name].append(value)
            missing_value = to_float(row.get(f"{side}_missing_critical_evidence_0_1"))
            if missing_value is not None:
                by_source[source]["missing_critical_evidence_0_1"].append(missing_value)
                by_comparison_source[comparison][source]["missing_critical_evidence_0_1"].append(missing_value)

    def render_stats(metrics: dict[str, list[float]]) -> dict[str, dict[str, float | int | None]]:
        return {
            metric: {"n": len(values), "mean": mean(values) if values else None}
            for metric, values in sorted(metrics.items())
        }

    return {
        "missing_key_rows": missing_key_rows,
        "sources": {source: render_stats(metrics) for source, metrics in sorted(by_source.items())},
        "by_comparison": {
            comparison: {source: render_stats(metrics) for source, metrics in sorted(source_metrics.items())}
            for comparison, source_metrics in sorted(by_comparison_source.items())
        },
    }


def summarize_preferences(review_rows: list[dict[str, str]], key_by_case: dict[str, dict[str, str]]) -> dict[str, Any]:
    overall = Counter()
    family_overall = Counter()
    by_comparison: dict[str, Counter[str]] = defaultdict(Counter)
    family_by_comparison: dict[str, Counter[str]] = defaultdict(Counter)
    by_bucket: dict[str, Counter[str]] = defaultdict(Counter)

    for row in review_rows:
        key = key_by_case.get(row.get("review_case_id", ""))
        if not key:
            continue
        winner = normalize_preference(row.get("preference", ""), key)
        if winner is None:
            continue
        comparison = key.get("comparison", "")
        bucket = key.get("bucket", "")
        family = source_family(winner) if winner not in {"tie", "neither", "unparsed"} else winner
        overall[winner] += 1
        family_overall[family] += 1
        by_comparison[comparison][winner] += 1
        family_by_comparison[comparison][family] += 1
        by_bucket[bucket][family] += 1

    utility_wins = family_overall.get("utility", 0)
    baseline_wins = family_overall.get("baseline", 0)
    decisive = utility_wins + baseline_wins
    return {
        "overall_source": dict(overall),
        "overall_family": dict(family_overall),
        "by_comparison_source": {key: dict(value) for key, value in sorted(by_comparison.items())},
        "by_comparison_family": {key: dict(value) for key, value in sorted(family_by_comparison.items())},
        "by_bucket_family": {key: dict(value) for key, value in sorted(by_bucket.items())},
        "utility_vs_baseline_decisive_n": decisive,
        "utility_family_win_rate_excluding_ties": utility_wins / decisive if decisive else None,
        "binomial_p_two_sided": exact_two_sided_binomial_p(utility_wins, decisive) if decisive else None,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = ["# Context-Expanded Evidence Review Analysis", ""]
    lines.append("## Review Files")
    lines.append("")
    for path in payload["completed_review_csvs"]:
        lines.append(f"- `{path}`")
    lines.append("")
    lines.append("## Source Score Means")
    lines.append("")
    lines.append("| Source | Metric | n | Mean |")
    lines.append("| --- | --- | ---: | ---: |")
    for source, metrics in payload["score_summary"]["sources"].items():
        for metric, stats in metrics.items():
            mean_value = stats["mean"]
            mean_text = f"{mean_value:.3f}" if mean_value is not None else "--"
            lines.append(f"| {source} | {metric} | {stats['n']} | {mean_text} |")

    lines.append("")
    lines.append("## Preferences")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(payload["preference_summary"], indent=2, ensure_ascii=False))
    lines.append("```")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    key_rows = load_csv(Path(args.answer_key_csv))
    key_by_case = {row["review_case_id"]: row for row in key_rows}
    review_rows: list[dict[str, str]] = []
    for path in args.completed_review_csv:
        review_rows.extend(load_csv(Path(path)))

    payload = {
        "completed_review_csvs": args.completed_review_csv,
        "answer_key_csv": args.answer_key_csv,
        "review_rows": len(review_rows),
        "key_rows": len(key_rows),
        "score_summary": summarize_scores(review_rows, key_by_case),
        "preference_summary": summarize_preferences(review_rows, key_by_case),
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_md).write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["preference_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
