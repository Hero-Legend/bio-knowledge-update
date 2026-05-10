"""Create a blinded review packet for context-expanded evidence packaging.

This packet is intentionally post-hoc: it asks experts whether adding document
title/global and adjacent sentence context improves human-facing evidence
adequacy for cases where prior reviewers flagged missing context.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


SENTENCE_RE = re.compile(r"^\[(\d+)\]\s*(.*)$")
PRIORITY_BUCKETS = [
    "baseline_only_correct",
    "utility_only_correct",
    "multi_evidence_utility_failure",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export context-expanded evidence review packet.")
    parser.add_argument("--strict-review-csv", required=True)
    parser.add_argument("--strict-key-csv", required=True)
    parser.add_argument("--baseline-predictions", required=True)
    parser.add_argument("--utility-predictions", required=True)
    parser.add_argument("--output-review-csv", required=True)
    parser.add_argument("--output-key-csv", required=True)
    parser.add_argument("--output-rubric-md", required=True)
    parser.add_argument("--max-cases", type=int, default=45)
    parser.add_argument("--seed", type=int, default=20260427)
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_jsonl_index(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            index[(str(row["document_id"]), str(row["pair_id"]))] = row
    return index


def parse_sentence_map(document_context: str) -> dict[int, str]:
    sentence_map: dict[int, str] = {}
    current_id: int | None = None
    current_parts: list[str] = []
    for raw_line in document_context.splitlines():
        match = SENTENCE_RE.match(raw_line)
        if match:
            if current_id is not None:
                sentence_map[current_id] = " ".join(part.strip() for part in current_parts).strip()
            current_id = int(match.group(1))
            current_parts = [match.group(2)]
        elif current_id is not None:
            current_parts.append(raw_line)
    if current_id is not None:
        sentence_map[current_id] = " ".join(part.strip() for part in current_parts).strip()
    return sentence_map


def expand_ids(ids: list[int], sentence_map: dict[int, str], mode: str) -> list[int]:
    selected = {int(item) for item in ids}
    if mode in {"title", "title_adjacent"} and 0 in sentence_map:
        selected.add(0)
    if mode in {"adjacent", "title_adjacent"}:
        for sentence_id in list(selected):
            for neighbor in (sentence_id - 1, sentence_id + 1):
                if neighbor in sentence_map:
                    selected.add(neighbor)
    return sorted(selected)


def render_evidence(ids: list[int], sentence_map: dict[int, str]) -> str:
    if not ids:
        return "(No evidence sentence selected.)"
    lines = []
    for sentence_id in sorted(set(ids)):
        text = sentence_map.get(sentence_id, "<sentence not available in packet context>")
        lines.append(f"[{sentence_id}] {text}")
    return "\n".join(lines)


def parse_ids(value: Any) -> list[int]:
    if isinstance(value, list):
        return [int(item) for item in value]
    if value in (None, ""):
        return []
    loaded = json.loads(str(value))
    return [int(item) for item in loaded]


def choose_cases(key_rows: list[dict[str, str]], max_cases: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in key_rows:
        if row.get("bucket") in PRIORITY_BUCKETS:
            by_bucket[row["bucket"]].append(row)
    for rows in by_bucket.values():
        rng.shuffle(rows)

    selected: list[dict[str, str]] = []
    bucket_order = [bucket for bucket in PRIORITY_BUCKETS if by_bucket.get(bucket)]
    cursor = 0
    while len(selected) < max_cases and bucket_order:
        bucket = bucket_order[cursor % len(bucket_order)]
        if by_bucket[bucket]:
            selected.append(by_bucket[bucket].pop())
        bucket_order = [item for item in bucket_order if by_bucket[item]]
        cursor += 1
    rng.shuffle(selected)
    return selected


def write_rubric(path: Path) -> None:
    rubric = """# Context-Expanded Evidence Review Rubric

This packet tests whether lightweight evidence packaging improves the evidence
shown to a human reviewer. Each case compares two anonymous evidence sets for
the same entity pair and target update.

Please score each set independently:

- Sufficiency (1-5): Does the set contain enough information to support the target relation and novelty label?
- Context adequacy (1-5): Does the set include the title/global framing or nearby sentence context needed to interpret the evidence?
- Biomedical plausibility (1-5): Is the implied biomedical reasoning plausible?
- Missing critical evidence (0/1): Is an essential sentence missing?

Then choose one preference: A better, B better, Tie, or Neither sufficient.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rubric, encoding="utf-8")


def main() -> None:
    args = parse_args()
    review_rows = {row["review_case_id"]: row for row in load_csv(Path(args.strict_review_csv))}
    key_rows = load_csv(Path(args.strict_key_csv))
    baseline_index = load_jsonl_index(Path(args.baseline_predictions))
    utility_index = load_jsonl_index(Path(args.utility_predictions))
    selected = choose_cases(key_rows, args.max_cases, args.seed)

    rng = random.Random(args.seed)
    output_review = Path(args.output_review_csv)
    output_key = Path(args.output_key_csv)
    output_review.parent.mkdir(parents=True, exist_ok=True)
    output_key.parent.mkdir(parents=True, exist_ok=True)

    review_fields = [
        "review_case_id",
        "source_review_case_id",
        "comparison",
        "bucket",
        "document_id",
        "pair_id",
        "head_entity",
        "tail_entity",
        "target_relation",
        "target_novelty",
        "document_context",
        "evidence_set_A",
        "evidence_set_B",
        "A_sufficiency_1_5",
        "A_context_adequacy_1_5",
        "A_biomedical_plausibility_1_5",
        "A_missing_critical_evidence_0_1",
        "B_sufficiency_1_5",
        "B_context_adequacy_1_5",
        "B_biomedical_plausibility_1_5",
        "B_missing_critical_evidence_0_1",
        "preference",
        "expert_notes",
    ]
    key_fields = [
        "review_case_id",
        "source_review_case_id",
        "comparison",
        "bucket",
        "document_id",
        "pair_id",
        "A_source",
        "B_source",
        "A_evidence_ids",
        "B_evidence_ids",
        "gold_evidence_ids",
    ]

    comparisons = [
        ("utility_original_vs_utility_title_adjacent", "utility", "original", "utility", "title_adjacent"),
        ("baseline_original_vs_baseline_title_adjacent", "baseline", "original", "baseline", "title_adjacent"),
        ("baseline_original_vs_utility_title_adjacent", "baseline", "original", "utility", "title_adjacent"),
    ]

    with output_review.open("w", encoding="utf-8-sig", newline="") as review_handle, output_key.open(
        "w", encoding="utf-8-sig", newline=""
    ) as key_handle:
        review_writer = csv.DictWriter(review_handle, fieldnames=review_fields)
        key_writer = csv.DictWriter(key_handle, fieldnames=key_fields)
        review_writer.writeheader()
        key_writer.writeheader()

        case_index = 1
        for selected_row in selected:
            source_case_id = selected_row["review_case_id"]
            base_review = review_rows.get(source_case_id)
            if not base_review:
                continue
            sentence_map = parse_sentence_map(base_review["document_context"])
            key = (selected_row["document_id"], selected_row["pair_id"])
            model_rows = {
                "baseline": baseline_index.get(key),
                "utility": utility_index.get(key),
            }
            if not model_rows["baseline"] or not model_rows["utility"]:
                continue
            for comparison, left_model, left_mode, right_model, right_mode in comparisons:
                left_ids = parse_ids(model_rows[left_model].get("pred_evidence_sentence_ids"))
                right_ids = parse_ids(model_rows[right_model].get("pred_evidence_sentence_ids"))
                left_ids = expand_ids(left_ids, sentence_map, left_mode)
                right_ids = expand_ids(right_ids, sentence_map, right_mode)
                if left_ids == right_ids:
                    continue
                sources = [
                    (f"{left_model}_{left_mode}", left_ids),
                    (f"{right_model}_{right_mode}", right_ids),
                ]
                rng.shuffle(sources)
                review_case_id = f"CTX-{case_index:03d}"
                case_index += 1
                review_writer.writerow(
                    {
                        "review_case_id": review_case_id,
                        "source_review_case_id": source_case_id,
                        "comparison": comparison,
                        "bucket": selected_row["bucket"],
                        "document_id": selected_row["document_id"],
                        "pair_id": selected_row["pair_id"],
                        "head_entity": base_review["head_entity"],
                        "tail_entity": base_review["tail_entity"],
                        "target_relation": base_review["target_relation"],
                        "target_novelty": base_review["target_novelty"],
                        "document_context": base_review["document_context"],
                        "evidence_set_A": render_evidence(sources[0][1], sentence_map),
                        "evidence_set_B": render_evidence(sources[1][1], sentence_map),
                        "A_sufficiency_1_5": "",
                        "A_context_adequacy_1_5": "",
                        "A_biomedical_plausibility_1_5": "",
                        "A_missing_critical_evidence_0_1": "",
                        "B_sufficiency_1_5": "",
                        "B_context_adequacy_1_5": "",
                        "B_biomedical_plausibility_1_5": "",
                        "B_missing_critical_evidence_0_1": "",
                        "preference": "",
                        "expert_notes": "",
                    }
                )
                key_writer.writerow(
                    {
                        "review_case_id": review_case_id,
                        "source_review_case_id": source_case_id,
                        "comparison": comparison,
                        "bucket": selected_row["bucket"],
                        "document_id": selected_row["document_id"],
                        "pair_id": selected_row["pair_id"],
                        "A_source": sources[0][0],
                        "B_source": sources[1][0],
                        "A_evidence_ids": json.dumps(sources[0][1]),
                        "B_evidence_ids": json.dumps(sources[1][1]),
                        "gold_evidence_ids": selected_row["gold_evidence_ids"],
                    }
                )

    write_rubric(Path(args.output_rubric_md))
    print(
        json.dumps(
            {
                "source_cases": len(selected),
                "review_rows": case_index - 1,
                "review_csv": str(output_review),
                "key_csv": str(output_key),
                "rubric_md": str(args.output_rubric_md),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
