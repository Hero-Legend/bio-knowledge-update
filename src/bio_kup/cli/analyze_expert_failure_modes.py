"""Summarize failure modes from completed blinded expert evidence reviews."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


THEME_PATTERNS: dict[str, list[str]] = {
    "title_or_global_context": [
        r"\btitle\b",
        r"global context",
        r"broader cohort context",
        r"broader context",
        r"overall context",
        r"helpful global context",
        r"series examined",
        r"frames? the",
    ],
    "missing_critical_sentence": [
        r"misses? the crucial",
        r"lacks? the critical",
        r"missing the critical",
        r"actual data",
        r"insufficient",
        r"solely on the title",
        r"just the title",
        r"only contains the title",
        r"only the title",
        r"lacks phenotype linkage",
        r"required mutation info",
    ],
    "directness_specificity": [
        r"more direct",
        r"explicitly",
        r"directly connects",
        r"directly demonstrates",
        r"clearly state",
        r"stronger baseline",
        r"complete genetic context",
    ],
    "comprehensiveness": [
        r"more comprehensive",
        r"complete",
        r"context linking",
        r"pairs the methodology",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze expert-review failure modes.")
    parser.add_argument("--completed-review-csv", action="append", required=True)
    parser.add_argument("--answer-key-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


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


def classify_themes(note: str) -> list[str]:
    lowered = note.lower()
    matched: list[str] = []
    for theme, patterns in THEME_PATTERNS.items():
        if any(re.search(pattern, lowered) for pattern in patterns):
            matched.append(theme)
    if not matched:
        matched.append("other")
    return matched


def build_payload(
    review_rows_by_reviewer: dict[str, list[dict[str, str]]],
    key_by_case: dict[str, dict[str, str]],
) -> dict[str, Any]:
    theme_counts: Counter[str] = Counter()
    theme_counts_by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    examples_by_theme: dict[str, list[dict[str, str]]] = defaultdict(list)
    reviewer_totals: dict[str, Counter[str]] = defaultdict(Counter)
    total_baseline_win_rows = 0

    for reviewer_id, rows in review_rows_by_reviewer.items():
        for row in rows:
            case_id = row.get("review_case_id", "")
            key = key_by_case.get(case_id)
            if not key:
                continue
            winner = normalize_preference(row.get("preference", ""), key)
            if winner != "baseline":
                continue
            total_baseline_win_rows += 1
            reviewer_totals[reviewer_id]["baseline_win_rows"] += 1
            note = row.get("expert_notes", "").strip()
            themes = classify_themes(note)
            for theme in themes:
                theme_counts[theme] += 1
                theme_counts_by_bucket[key.get("bucket", "")][theme] += 1
                reviewer_totals[reviewer_id][theme] += 1
                if len(examples_by_theme[theme]) < 5:
                    examples_by_theme[theme].append(
                        {
                            "review_case_id": case_id,
                            "reviewer_id": reviewer_id,
                            "bucket": key.get("bucket", ""),
                            "note": note,
                        }
                    )

    theme_share = {
        theme: count / total_baseline_win_rows if total_baseline_win_rows else None
        for theme, count in theme_counts.items()
    }

    return {
        "total_baseline_win_rows": total_baseline_win_rows,
        "theme_counts": dict(theme_counts),
        "theme_share_among_baseline_wins": theme_share,
        "theme_counts_by_bucket": {
            bucket: dict(counter) for bucket, counter in theme_counts_by_bucket.items()
        },
        "reviewer_theme_counts": {
            reviewer_id: dict(counter) for reviewer_id, counter in reviewer_totals.items()
        },
        "example_notes": dict(examples_by_theme),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = ["# Expert Failure-Mode Analysis", ""]
    lines.append(
        f"Baseline-favored review rows: **{payload['total_baseline_win_rows']}**"
    )
    lines.append("")
    lines.append("## Theme Counts")
    lines.append("")
    lines.append("| Theme | Count | Share Among Baseline-Favored Rows |")
    lines.append("| --- | ---: | ---: |")
    for theme, count in sorted(
        payload["theme_counts"].items(),
        key=lambda item: (-item[1], item[0]),
    ):
        share = payload["theme_share_among_baseline_wins"].get(theme)
        share_text = f"{share:.3f}" if share is not None else "--"
        lines.append(f"| {theme} | {count} | {share_text} |")
    lines.append("")
    lines.append("## Theme Counts By Bucket")
    lines.append("")
    for bucket, counts in sorted(payload["theme_counts_by_bucket"].items()):
        lines.append(f"### {bucket}")
        lines.append("")
        lines.append("| Theme | Count |")
        lines.append("| --- | ---: |")
        for theme, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"| {theme} | {count} |")
        lines.append("")
    lines.append("## Example Notes")
    lines.append("")
    for theme, examples in sorted(payload["example_notes"].items()):
        lines.append(f"### {theme}")
        lines.append("")
        for example in examples:
            lines.append(
                f"- `{example['review_case_id']}` ({example['reviewer_id']}, {example['bucket']}): "
                f"{example['note']}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    args = parse_args()
    key_rows = load_csv(Path(args.answer_key_csv))
    key_by_case = {row["review_case_id"]: row for row in key_rows}

    review_rows_by_reviewer: dict[str, list[dict[str, str]]] = {}
    for review_csv in args.completed_review_csv:
        path = Path(review_csv)
        review_rows_by_reviewer[path.stem] = load_csv(path)

    payload = build_payload(review_rows_by_reviewer, key_by_case)

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    output_md.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
