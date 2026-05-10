from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze CDR external-validation disagreement cases between evidence-first and utility-aware models."
    )
    parser.add_argument("--cdr-test", required=True, help="Converted CDR test JSONL file.")
    parser.add_argument("--evidence-first", required=True, help="Evidence-first test_predictions.jsonl.")
    parser.add_argument("--utility-aware", required=True, help="Utility-aware test_predictions.jsonl.")
    parser.add_argument("--output-dir", required=True, help="Directory for markdown and JSONL outputs.")
    parser.add_argument("--max-cases", type=int, default=12, help="Maximum qualitative cases to export.")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def relation_correct(item: dict[str, Any]) -> bool:
    return item["gold_relation"] == item["pred_relation"]


def safe_mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def evidence_scores(gold_ids: list[int], pred_ids: list[int]) -> dict[str, float]:
    gold = set(gold_ids)
    pred = set(pred_ids)
    if not gold and not pred:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact": 1.0}
    if not pred:
        precision = 0.0
    else:
        precision = len(gold & pred) / len(pred)
    if not gold:
        recall = 0.0
    else:
        recall = len(gold & pred) / len(gold)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "exact": float(gold == pred)}


def cdr_pair_lookup(docs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for doc in docs:
        entities = {entity["entity_id"]: entity for entity in doc["entities"]}
        for index, pair in enumerate(doc["candidate_pairs"]):
            pair_id = f"{doc['document_id']}:{index}"
            lookup[pair_id] = {
                "document_id": doc["document_id"],
                "sentences": doc["sentences"],
                "pair": pair,
                "head": entities.get(pair["head_id"], {"text": pair["head_id"]}),
                "tail": entities.get(pair["tail_id"], {"text": pair["tail_id"]}),
            }
    return lookup


def sentence_pack(sentences: list[str], ids: list[int]) -> list[str]:
    packed = []
    for sid in ids:
        if 0 <= sid < len(sentences):
            packed.append(f"S{sid}: {sentences[sid]}")
    return packed


def relation_score(item: dict[str, Any], label: str) -> float:
    return float(item.get("relation_scores", {}).get(label, 0.0))


def case_priority(ev_item: dict[str, Any], ua_item: dict[str, Any]) -> float:
    gold = ev_item["gold_relation"]
    ev_pred = ev_item["pred_relation"]
    ua_pred = ua_item["pred_relation"]
    if gold == "none":
        return relation_score(ev_item, "CID") - relation_score(ua_item, "CID")
    if ua_pred == gold and ev_pred != gold:
        return relation_score(ua_item, gold) - relation_score(ev_item, gold)
    if ev_pred == gold and ua_pred != gold:
        return relation_score(ev_item, gold) - relation_score(ua_item, gold)
    return abs(relation_score(ua_item, "CID") - relation_score(ev_item, "CID"))


def build_case(
    pair_id: str,
    ev_item: dict[str, Any],
    ua_item: dict[str, Any],
    lookup: dict[str, dict[str, Any]],
    reason: str,
) -> dict[str, Any]:
    meta = lookup[pair_id]
    sentences = meta["sentences"]
    return {
        "pair_id": pair_id,
        "document_id": meta["document_id"],
        "reason": reason,
        "head": ev_item["head_text"],
        "tail": ev_item["tail_text"],
        "gold_relation": ev_item["gold_relation"],
        "evidence_first_prediction": ev_item["pred_relation"],
        "utility_aware_prediction": ua_item["pred_relation"],
        "evidence_first_cid_score": relation_score(ev_item, "CID"),
        "utility_aware_cid_score": relation_score(ua_item, "CID"),
        "gold_evidence": sentence_pack(sentences, ev_item["gold_evidence_sentence_ids"]),
        "evidence_first_evidence": sentence_pack(sentences, ev_item["pred_evidence_sentence_ids"]),
        "utility_aware_evidence": sentence_pack(sentences, ua_item["pred_evidence_sentence_ids"]),
    }


def write_markdown(
    path: Path,
    summary: dict[str, Any],
    buckets: Counter[str],
    cases: list[dict[str, Any]],
) -> None:
    lines = [
        "# CDR External-Validation Disagreement Analysis",
        "",
        "This report compares the CDR test-set predictions of the evidence-first and utility-aware BioLinkBERT models.",
        "",
        "## Relation-Level Summary",
        "",
        "| Category | Count |",
        "|---|---:|",
    ]
    for key in ("both_correct", "utility_only_correct", "evidence_first_only_correct", "both_wrong"):
        lines.append(f"| {key} | {summary[key]} |")
    lines.extend(
        [
            "",
            "## Utility-Only Correct Cases",
            "",
            "| Error type repaired by utility-aware model | Count |",
            "|---|---:|",
        ]
    )
    for key, value in sorted(buckets.items()):
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Evidence Behavior",
            "",
            "| Model/subset | Mean evidence F1 | Mean evidence recall | Mean predicted evidence count |",
            "|---|---:|---:|---:|",
            (
                f"| Evidence-first, all pairs | {summary['ev_evidence_f1_all']:.4f} | "
                f"{summary['ev_evidence_recall_all']:.4f} | {summary['ev_pred_evidence_count_all']:.2f} |"
            ),
            (
                f"| Utility-aware, all pairs | {summary['ua_evidence_f1_all']:.4f} | "
                f"{summary['ua_evidence_recall_all']:.4f} | {summary['ua_pred_evidence_count_all']:.2f} |"
            ),
            (
                f"| Evidence-first, utility-only-correct pairs | {summary['ev_evidence_f1_utility_only']:.4f} | "
                f"{summary['ev_evidence_recall_utility_only']:.4f} | {summary['ev_pred_evidence_count_utility_only']:.2f} |"
            ),
            (
                f"| Utility-aware, utility-only-correct pairs | {summary['ua_evidence_f1_utility_only']:.4f} | "
                f"{summary['ua_evidence_recall_utility_only']:.4f} | {summary['ua_pred_evidence_count_utility_only']:.2f} |"
            ),
            "",
            "## Qualitative Cases",
            "",
        ]
    )
    for index, case in enumerate(cases, start=1):
        lines.extend(
            [
                f"### Case {index}: {case['reason']}",
                "",
                f"- Pair: {case['head']} -> {case['tail']} ({case['pair_id']})",
                f"- Gold relation: {case['gold_relation']}",
                f"- Evidence-first: {case['evidence_first_prediction']} (CID score {case['evidence_first_cid_score']:.4f})",
                f"- Utility-aware: {case['utility_aware_prediction']} (CID score {case['utility_aware_cid_score']:.4f})",
                f"- Gold evidence: {' | '.join(case['gold_evidence']) if case['gold_evidence'] else 'none'}",
                f"- Evidence-first evidence: {' | '.join(case['evidence_first_evidence']) if case['evidence_first_evidence'] else 'none'}",
                f"- Utility-aware evidence: {' | '.join(case['utility_aware_evidence']) if case['utility_aware_evidence'] else 'none'}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    docs = read_jsonl(Path(args.cdr_test))
    lookup = cdr_pair_lookup(docs)
    ev_predictions = {item["pair_id"]: item for item in read_jsonl(Path(args.evidence_first))}
    ua_predictions = {item["pair_id"]: item for item in read_jsonl(Path(args.utility_aware))}
    shared_pair_ids = sorted(set(ev_predictions) & set(ua_predictions) & set(lookup))

    relation_counts = Counter()
    utility_only_buckets: Counter[str] = Counter()
    ev_evidence_all: list[dict[str, float]] = []
    ua_evidence_all: list[dict[str, float]] = []
    ev_evidence_utility_only: list[dict[str, float]] = []
    ua_evidence_utility_only: list[dict[str, float]] = []
    qualitative_pool: list[tuple[float, dict[str, Any]]] = []

    for pair_id in shared_pair_ids:
        ev_item = ev_predictions[pair_id]
        ua_item = ua_predictions[pair_id]
        ev_correct = relation_correct(ev_item)
        ua_correct = relation_correct(ua_item)
        gold_ids = ev_item["gold_evidence_sentence_ids"]
        ev_scores = evidence_scores(gold_ids, ev_item["pred_evidence_sentence_ids"])
        ua_scores = evidence_scores(gold_ids, ua_item["pred_evidence_sentence_ids"])
        ev_evidence_all.append(ev_scores | {"count": len(ev_item["pred_evidence_sentence_ids"])})
        ua_evidence_all.append(ua_scores | {"count": len(ua_item["pred_evidence_sentence_ids"])})

        if ev_correct and ua_correct:
            relation_counts["both_correct"] += 1
        elif (not ev_correct) and ua_correct:
            relation_counts["utility_only_correct"] += 1
            ev_evidence_utility_only.append(ev_scores | {"count": len(ev_item["pred_evidence_sentence_ids"])})
            ua_evidence_utility_only.append(ua_scores | {"count": len(ua_item["pred_evidence_sentence_ids"])})
            if ev_item["gold_relation"] == "none" and ev_item["pred_relation"] == "CID":
                reason = "false_positive_suppressed"
            elif ev_item["gold_relation"] == "CID" and ev_item["pred_relation"] == "none":
                reason = "false_negative_recovered"
            else:
                reason = "other_relation_repair"
            utility_only_buckets[reason] += 1
            qualitative_pool.append(
                (case_priority(ev_item, ua_item), build_case(pair_id, ev_item, ua_item, lookup, reason))
            )
        elif ev_correct and (not ua_correct):
            relation_counts["evidence_first_only_correct"] += 1
            if len(qualitative_pool) < args.max_cases * 3:
                reason = "utility_aware_regression"
                qualitative_pool.append(
                    (case_priority(ev_item, ua_item), build_case(pair_id, ev_item, ua_item, lookup, reason))
                )
        else:
            relation_counts["both_wrong"] += 1

    qualitative_cases = [
        case for _, case in sorted(qualitative_pool, key=lambda item: item[0], reverse=True)[: args.max_cases]
    ]

    summary = {
        "total_pairs": len(shared_pair_ids),
        "both_correct": relation_counts["both_correct"],
        "utility_only_correct": relation_counts["utility_only_correct"],
        "evidence_first_only_correct": relation_counts["evidence_first_only_correct"],
        "both_wrong": relation_counts["both_wrong"],
        "ev_evidence_f1_all": safe_mean([item["f1"] for item in ev_evidence_all]),
        "ua_evidence_f1_all": safe_mean([item["f1"] for item in ua_evidence_all]),
        "ev_evidence_recall_all": safe_mean([item["recall"] for item in ev_evidence_all]),
        "ua_evidence_recall_all": safe_mean([item["recall"] for item in ua_evidence_all]),
        "ev_pred_evidence_count_all": safe_mean([item["count"] for item in ev_evidence_all]),
        "ua_pred_evidence_count_all": safe_mean([item["count"] for item in ua_evidence_all]),
        "ev_evidence_f1_utility_only": safe_mean([item["f1"] for item in ev_evidence_utility_only]),
        "ua_evidence_f1_utility_only": safe_mean([item["f1"] for item in ua_evidence_utility_only]),
        "ev_evidence_recall_utility_only": safe_mean([item["recall"] for item in ev_evidence_utility_only]),
        "ua_evidence_recall_utility_only": safe_mean([item["recall"] for item in ua_evidence_utility_only]),
        "ev_pred_evidence_count_utility_only": safe_mean([item["count"] for item in ev_evidence_utility_only]),
        "ua_pred_evidence_count_utility_only": safe_mean([item["count"] for item in ua_evidence_utility_only]),
        "utility_only_buckets": dict(utility_only_buckets),
    }

    (output_dir / "cdr_disagreement_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    with (output_dir / "cdr_qualitative_cases.jsonl").open("w", encoding="utf-8") as handle:
        for case in qualitative_cases:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    write_markdown(output_dir / "cdr_disagreement_analysis.md", summary, utility_only_buckets, qualitative_cases)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
