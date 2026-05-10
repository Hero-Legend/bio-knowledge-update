"""Export blinded evidence-review packets for domain-expert validation.

The output is designed for a clinician/biologist to judge whether two anonymous
evidence sets support the same biomedical relation update. A separate answer key
keeps the model identity and correctness labels hidden from reviewers.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from bio_kup.data import flatten_documents
from bio_kup.registry import build_dataset
from bio_kup.schemas import PairExample


BUCKETS = [
    "utility_only_correct",
    "baseline_only_correct",
    "both_correct_different_evidence",
    "multi_evidence_utility_failure",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create blinded evidence-review CSVs for Paper 2.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--dataset", default="biored")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--baseline-predictions", required=True)
    parser.add_argument("--utility-predictions", required=True)
    parser.add_argument("--output-review-csv", required=True)
    parser.add_argument("--output-key-csv", required=True)
    parser.add_argument("--output-rubric-md", required=True)
    parser.add_argument("--cases-per-bucket", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20260422)
    parser.add_argument("--max-document-chars", type=int, default=2200)
    parser.add_argument(
        "--require-evidence-difference",
        action="store_true",
        help="Keep only cases where the two models select different evidence sets.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_pair_index(dataset_name: str, dataset_root: Path, split: str) -> dict[tuple[str, str], PairExample]:
    dataset = build_dataset(dataset_name, dataset_root / dataset_name)
    return {
        (pair.document_id, pair.pair_id): pair
        for pair in flatten_documents(dataset.load_split(split))
    }


def prediction_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (str(row["document_id"]), str(row["pair_id"])): row
        for row in rows
        if "document_id" in row and "pair_id" in row
    }


def full_correct(row: dict[str, Any]) -> bool:
    return (
        row.get("gold_relation") == row.get("pred_relation")
        and set(row.get("gold_evidence_sentence_ids") or []) == set(row.get("pred_evidence_sentence_ids") or [])
        and row.get("gold_novelty") == row.get("pred_novelty")
    )


def evidence_differs(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return set(a.get("pred_evidence_sentence_ids") or []) != set(b.get("pred_evidence_sentence_ids") or [])


def sentence_texts(pair: PairExample, sentence_ids: list[int]) -> str:
    if not sentence_ids:
        return "(No evidence sentence selected.)"
    rendered = []
    for sentence_id in sorted(set(int(item) for item in sentence_ids)):
        if 0 <= sentence_id < len(pair.sentences):
            rendered.append(f"[{sentence_id}] {pair.sentences[sentence_id]}")
        else:
            rendered.append(f"[{sentence_id}] <sentence id outside document range>")
    return "\n".join(rendered)


def compact_document(pair: PairExample, max_chars: int) -> str:
    rendered = "\n".join(f"[{idx}] {sentence}" for idx, sentence in enumerate(pair.sentences))
    if len(rendered) <= max_chars:
        return rendered
    return rendered[: max_chars - 40].rstrip() + "\n...[document truncated for review packet]"


def bucket_example(
    baseline: dict[str, Any],
    utility: dict[str, Any],
    pair: PairExample,
) -> str | None:
    baseline_ok = full_correct(baseline)
    utility_ok = full_correct(utility)
    gold_evidence_count = len(set(baseline.get("gold_evidence_sentence_ids") or []))
    if utility_ok and not baseline_ok:
        return "utility_only_correct"
    if baseline_ok and not utility_ok:
        return "baseline_only_correct"
    if baseline_ok and utility_ok and evidence_differs(baseline, utility):
        return "both_correct_different_evidence"
    if gold_evidence_count > 1 and not utility_ok:
        return "multi_evidence_utility_failure"
    return None


def choose_cases(
    baseline_rows: dict[tuple[str, str], dict[str, Any]],
    utility_rows: dict[tuple[str, str], dict[str, Any]],
    pair_index: dict[tuple[str, str], PairExample],
    cases_per_bucket: int,
    seed: int,
    require_evidence_difference: bool,
) -> list[tuple[str, tuple[str, str], dict[str, Any], dict[str, Any], PairExample]]:
    rng = random.Random(seed)
    bucketed: dict[str, list[tuple[tuple[str, str], dict[str, Any], dict[str, Any], PairExample]]] = defaultdict(list)
    for key in sorted(set(baseline_rows) & set(utility_rows) & set(pair_index)):
        baseline = baseline_rows[key]
        utility = utility_rows[key]
        pair = pair_index[key]
        if require_evidence_difference and not evidence_differs(baseline, utility):
            continue
        bucket = bucket_example(baseline, utility, pair)
        if bucket:
            bucketed[bucket].append((key, baseline, utility, pair))

    selected: list[tuple[str, tuple[str, str], dict[str, Any], dict[str, Any], PairExample]] = []
    for bucket in BUCKETS:
        rows = bucketed.get(bucket, [])
        rng.shuffle(rows)
        selected.extend((bucket, key, baseline, utility, pair) for key, baseline, utility, pair in rows[:cases_per_bucket])
    rng.shuffle(selected)
    return selected


def write_rubric(path: Path) -> None:
    rubric = """# Blinded Evidence Review Rubric

For each case, please review the biomedical entity pair, target relation, novelty label, document context, and two anonymous evidence sets.

Score each evidence set independently:

- Sufficiency (1-5): Does the evidence alone provide enough support for the target relation and novelty label?
- Relevance (1-5): Are the selected sentences directly relevant to the entity pair?
- Biomedical plausibility (1-5): Is the reasoning implied by the evidence medically or biologically plausible?
- Missing critical evidence (0/1): Is an essential supporting sentence missing?

Then choose one preference:

- A better
- B better
- Tie
- Neither sufficient

Please do not try to infer which model produced A or B. The evidence sets are randomized per case.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rubric, encoding="utf-8")


def main() -> None:
    args = parse_args()
    pair_index = load_pair_index(args.dataset, Path(args.dataset_root), args.split)
    baseline_rows = prediction_index(load_jsonl(Path(args.baseline_predictions)))
    utility_rows = prediction_index(load_jsonl(Path(args.utility_predictions)))
    selected = choose_cases(
        baseline_rows,
        utility_rows,
        pair_index,
        cases_per_bucket=args.cases_per_bucket,
        seed=args.seed,
        require_evidence_difference=args.require_evidence_difference,
    )

    rng = random.Random(args.seed)
    review_path = Path(args.output_review_csv)
    key_path = Path(args.output_key_csv)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    review_fields = [
        "review_case_id",
        "bucket",
        "document_id",
        "pair_id",
        "head_entity",
        "tail_entity",
        "head_type",
        "tail_type",
        "target_relation",
        "target_novelty",
        "document_context",
        "evidence_set_A",
        "evidence_set_B",
        "A_sufficiency_1_5",
        "A_relevance_1_5",
        "A_biomedical_plausibility_1_5",
        "A_missing_critical_evidence_0_1",
        "B_sufficiency_1_5",
        "B_relevance_1_5",
        "B_biomedical_plausibility_1_5",
        "B_missing_critical_evidence_0_1",
        "preference",
        "expert_notes",
    ]
    key_fields = [
        "review_case_id",
        "bucket",
        "document_id",
        "pair_id",
        "A_source",
        "B_source",
        "baseline_full_correct",
        "utility_full_correct",
        "baseline_pred_relation",
        "utility_pred_relation",
        "baseline_pred_novelty",
        "utility_pred_novelty",
        "baseline_pred_evidence_ids",
        "utility_pred_evidence_ids",
        "gold_evidence_ids",
    ]

    with review_path.open("w", encoding="utf-8-sig", newline="") as review_handle, key_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as key_handle:
        review_writer = csv.DictWriter(review_handle, fieldnames=review_fields)
        key_writer = csv.DictWriter(key_handle, fieldnames=key_fields)
        review_writer.writeheader()
        key_writer.writeheader()

        for index, (bucket, key, baseline, utility, pair) in enumerate(selected, start=1):
            a_is_utility = rng.random() < 0.5
            source_a = "utility_aware" if a_is_utility else "baseline"
            source_b = "baseline" if a_is_utility else "utility_aware"
            row_a = utility if a_is_utility else baseline
            row_b = baseline if a_is_utility else utility
            case_id = f"EVR-{index:03d}"
            review_writer.writerow(
                {
                    "review_case_id": case_id,
                    "bucket": bucket,
                    "document_id": pair.document_id,
                    "pair_id": pair.pair_id,
                    "head_entity": pair.head_text,
                    "tail_entity": pair.tail_text,
                    "head_type": pair.head_type,
                    "tail_type": pair.tail_type,
                    "target_relation": pair.relation_label,
                    "target_novelty": pair.novelty_label,
                    "document_context": compact_document(pair, args.max_document_chars),
                    "evidence_set_A": sentence_texts(pair, row_a.get("pred_evidence_sentence_ids") or []),
                    "evidence_set_B": sentence_texts(pair, row_b.get("pred_evidence_sentence_ids") or []),
                    "A_sufficiency_1_5": "",
                    "A_relevance_1_5": "",
                    "A_biomedical_plausibility_1_5": "",
                    "A_missing_critical_evidence_0_1": "",
                    "B_sufficiency_1_5": "",
                    "B_relevance_1_5": "",
                    "B_biomedical_plausibility_1_5": "",
                    "B_missing_critical_evidence_0_1": "",
                    "preference": "",
                    "expert_notes": "",
                }
            )
            key_writer.writerow(
                {
                    "review_case_id": case_id,
                    "bucket": bucket,
                    "document_id": pair.document_id,
                    "pair_id": pair.pair_id,
                    "A_source": source_a,
                    "B_source": source_b,
                    "baseline_full_correct": int(full_correct(baseline)),
                    "utility_full_correct": int(full_correct(utility)),
                    "baseline_pred_relation": baseline.get("pred_relation"),
                    "utility_pred_relation": utility.get("pred_relation"),
                    "baseline_pred_novelty": baseline.get("pred_novelty"),
                    "utility_pred_novelty": utility.get("pred_novelty"),
                    "baseline_pred_evidence_ids": json.dumps(baseline.get("pred_evidence_sentence_ids") or []),
                    "utility_pred_evidence_ids": json.dumps(utility.get("pred_evidence_sentence_ids") or []),
                    "gold_evidence_ids": json.dumps(baseline.get("gold_evidence_sentence_ids") or []),
                }
            )

    write_rubric(Path(args.output_rubric_md))
    print(
        json.dumps(
            {
                "review_cases": len(selected),
                "require_evidence_difference": bool(args.require_evidence_difference),
                "review_csv": str(review_path),
                "key_csv": str(key_path),
                "rubric_md": str(args.output_rubric_md),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
