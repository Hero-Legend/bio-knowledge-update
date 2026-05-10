"""Analyze completed blinded expert evidence-review sheets."""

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
    "relevance_1_5",
    "biomedical_plausibility_1_5",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze expert evidence review scores.")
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


def summarize_scores(review_rows: list[dict[str, str]], key_by_case: dict[str, dict[str, str]]) -> dict[str, Any]:
    by_source: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    missing_rows = 0
    for row in review_rows:
        case_id = row.get("review_case_id", "")
        key = key_by_case.get(case_id)
        if not key:
            missing_rows += 1
            continue
        for side in ["A", "B"]:
            source = key.get(f"{side}_source", "")
            if not source:
                continue
            for score_name in SCORE_FIELDS:
                value = to_float(row.get(f"{side}_{score_name}"))
                if value is not None:
                    by_source[source][score_name].append(value)
            missing_value = to_float(row.get(f"{side}_missing_critical_evidence_0_1"))
            if missing_value is not None:
                by_source[source]["missing_critical_evidence_0_1"].append(missing_value)
    summary: dict[str, Any] = {"missing_key_rows": missing_rows, "sources": {}}
    for source, metrics in by_source.items():
        summary["sources"][source] = {
            metric: {
                "n": len(values),
                "mean": mean(values) if values else None,
            }
            for metric, values in metrics.items()
        }
    return summary


def summarize_preferences(review_rows: list[dict[str, str]], key_by_case: dict[str, dict[str, str]]) -> dict[str, Any]:
    counts = Counter()
    by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    for row in review_rows:
        case_id = row.get("review_case_id", "")
        key = key_by_case.get(case_id)
        if not key:
            continue
        winner = normalize_preference(row.get("preference", ""), key)
        if winner is None:
            continue
        counts[winner] += 1
        by_bucket[key.get("bucket", "")][winner] += 1

    utility_wins = counts.get("utility_aware", 0)
    baseline_wins = counts.get("baseline", 0)
    decisive = utility_wins + baseline_wins
    return {
        "overall": dict(counts),
        "by_bucket": {bucket: dict(counter) for bucket, counter in by_bucket.items()},
        "utility_vs_baseline_decisive_n": decisive,
        "utility_win_rate_excluding_ties": utility_wins / decisive if decisive else None,
        "binomial_p_two_sided": exact_two_sided_binomial_p(utility_wins, decisive) if decisive else None,
    }


def summarize_review_rows(
    review_rows: list[dict[str, str]],
    key_by_case: dict[str, dict[str, str]],
    reviewer_id: str,
) -> dict[str, Any]:
    return {
        "reviewer_id": reviewer_id,
        "review_rows": len(review_rows),
        "score_summary": summarize_scores(review_rows, key_by_case),
        "preference_summary": summarize_preferences(review_rows, key_by_case),
    }


def pairwise_agreement(
    reviewer_rows: dict[str, list[dict[str, str]]],
    key_by_case: dict[str, dict[str, str]],
) -> dict[str, Any]:
    reviewer_ids = sorted(reviewer_rows)
    agreement: dict[str, Any] = {}
    if len(reviewer_ids) < 2:
        return agreement

    normalized_by_reviewer: dict[str, dict[str, str]] = {}
    for reviewer_id, rows in reviewer_rows.items():
        normalized: dict[str, str] = {}
        for row in rows:
            case_id = row.get("review_case_id", "")
            key = key_by_case.get(case_id)
            if not key:
                continue
            preference = normalize_preference(row.get("preference", ""), key)
            if preference is not None:
                normalized[case_id] = preference
        normalized_by_reviewer[reviewer_id] = normalized

    for idx, left in enumerate(reviewer_ids):
        for right in reviewer_ids[idx + 1 :]:
            left_rows = normalized_by_reviewer[left]
            right_rows = normalized_by_reviewer[right]
            shared = sorted(set(left_rows) & set(right_rows))
            if not shared:
                continue
            exact = sum(1 for case_id in shared if left_rows[case_id] == right_rows[case_id])
            agreement[f"{left}__vs__{right}"] = {
                "shared_cases": len(shared),
                "exact_match_rate": exact / len(shared),
            }
    return agreement


def render_markdown(payload: dict[str, Any]) -> str:
    lines = ["# Expert Evidence Review Analysis", ""]
    lines.append("## Reviewers")
    lines.append("")
    for reviewer in payload["reviewers"]:
        lines.append(
            f"- `{reviewer['reviewer_id']}`: {reviewer['review_rows']} rows, "
            f"{reviewer['preference_summary']['utility_vs_baseline_decisive_n']} decisive preference cases"
        )
    lines.append("")
    lines.append("## Score Means")
    lines.append("")
    lines.append("| Source | Metric | n | Mean |")
    lines.append("| --- | --- | ---: | ---: |")
    for source, metrics in sorted(payload["aggregate_score_summary"]["sources"].items()):
        for metric, stats in sorted(metrics.items()):
            mean_value = stats["mean"]
            mean_text = f"{mean_value:.3f}" if mean_value is not None else "--"
            lines.append(
                f"| {source} | {metric} | {stats['n']} | {mean_text} |"
            )
    lines.append("")
    lines.append("## Aggregate Preferences")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(payload["aggregate_preference_summary"], indent=2, ensure_ascii=False))
    lines.append("```")
    if payload["pairwise_agreement"]:
        lines.append("")
        lines.append("## Pairwise Agreement")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(payload["pairwise_agreement"], indent=2, ensure_ascii=False))
        lines.append("```")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    key_rows = load_csv(Path(args.answer_key_csv))
    key_by_case = {row["review_case_id"]: row for row in key_rows}
    reviewer_payloads: list[dict[str, Any]] = []
    reviewer_rows: dict[str, list[dict[str, str]]] = {}
    combined_rows: list[dict[str, str]] = []
    for review_csv in args.completed_review_csv:
        path = Path(review_csv)
        rows = load_csv(path)
        reviewer_id = path.stem
        reviewer_rows[reviewer_id] = rows
        combined_rows.extend(rows)
        reviewer_payloads.append(summarize_review_rows(rows, key_by_case, reviewer_id))
    payload = {
        "completed_review_csvs": args.completed_review_csv,
        "answer_key_csv": args.answer_key_csv,
        "review_rows": len(combined_rows),
        "key_rows": len(key_rows),
        "reviewers": reviewer_payloads,
        "aggregate_score_summary": summarize_scores(combined_rows, key_by_case),
        "aggregate_preference_summary": summarize_preferences(combined_rows, key_by_case),
        "pairwise_agreement": pairwise_agreement(reviewer_rows, key_by_case),
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_md).write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["aggregate_preference_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
