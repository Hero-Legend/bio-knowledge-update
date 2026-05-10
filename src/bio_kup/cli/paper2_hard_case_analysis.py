from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from bio_kup.registry import build_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Paper 2 hard cases from utility-view predictions.")
    parser.add_argument(
        "--comparison",
        nargs=3,
        action="append",
        metavar=("NAME", "BASELINE_UTILITY_JSONL", "PROPOSED_UTILITY_JSONL"),
        required=True,
        help="Named comparison. Can be repeated.",
    )
    parser.add_argument("--dataset", choices=["biored", "ddi2013", "chemprot"], default="biored")
    parser.add_argument("--dataset-root", help="Root folder containing dataset subfolders.")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--top-k", type=int, default=20)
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
) -> list[tuple[tuple[str, str], dict[str, Any], dict[str, Any]]]:
    baseline = {record_key(record): record for record in load_jsonl(baseline_path)}
    proposed = {record_key(record): record for record in load_jsonl(proposed_path)}
    common_keys = sorted(set(baseline) & set(proposed))
    if not common_keys:
        raise ValueError(f"No overlapping prediction keys between {baseline_path} and {proposed_path}")
    return [(key, baseline[key], proposed[key]) for key in common_keys]


def build_context_index(dataset: str, dataset_root: str | None, split: str) -> dict[tuple[str, str], dict[str, Any]]:
    if not dataset_root:
        return {}
    adapter = build_dataset(dataset, Path(dataset_root) / dataset)
    documents = adapter.load_split(split)
    context_index: dict[tuple[str, str], dict[str, Any]] = {}
    for document in documents:
        for pair_index, pair in enumerate(document.candidate_pairs):
            pair_id = f"{document.document_id}:{pair_index}"
            context_index[(str(document.document_id), pair_id)] = {
                "sentences": document.sentences,
                "document_text": document.document_text,
            }
    return context_index


def relation_ok(record: dict[str, Any] | None) -> bool:
    return bool(record) and record.get("gold_relation") == record.get("pred_relation")


def evidence_ok(record: dict[str, Any] | None) -> bool:
    return bool(record) and set(record.get("gold_evidence_sentence_ids", [])) == set(
        record.get("pred_evidence_sentence_ids", [])
    )


def novelty_present(record: dict[str, Any] | None) -> bool:
    return bool(record) and record.get("gold_novelty") is not None


def novelty_ok(record: dict[str, Any] | None) -> bool:
    return novelty_present(record) and record.get("gold_novelty") == record.get("pred_novelty")


def full_ok(record: dict[str, Any] | None) -> bool:
    return relation_ok(record) and evidence_ok(record) and novelty_ok(record)


def bool_score(value: bool) -> int:
    return 1 if value else 0


def evidence_token_f1(record: dict[str, Any]) -> float:
    gold = set(record.get("gold_evidence_sentence_ids", []))
    pred = set(record.get("pred_evidence_sentence_ids", []))
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    precision = len(gold & pred) / len(pred)
    recall = len(gold & pred) / len(gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def utility_values(record: dict[str, Any]) -> dict[str, int]:
    base_full = bool_score(full_ok(record.get("base")))
    sufficiency = bool_score(full_ok(record.get("evidence_only")))
    dropped = bool_score(full_ok(record.get("evidence_dropped")))
    distractor = bool_score(full_ok(record.get("distractor_only")))
    return {
        "base_full": base_full,
        "sufficiency_full": sufficiency,
        "dropped_full": dropped,
        "distractor_full": distractor,
        "necessity_full_drop": base_full - dropped,
        "utility_gain_full": sufficiency - distractor,
    }


def compact_sentences(context: dict[str, Any] | None, ids: list[int], limit: int = 6) -> list[dict[str, Any]]:
    if not context:
        return []
    sentences = context.get("sentences", [])
    selected_ids = sorted(set(idx for idx in ids if isinstance(idx, int)))
    rows = []
    for idx in selected_ids[:limit]:
        if 0 <= idx < len(sentences):
            rows.append({"sentence_id": idx, "text": sentences[idx]})
    return rows


def serialize_case(
    seed: str,
    key: tuple[str, str],
    baseline: dict[str, Any],
    proposed: dict[str, Any],
    context: dict[str, Any] | None,
) -> dict[str, Any]:
    base = baseline["base"]
    prop = proposed["base"]
    base_util = utility_values(baseline)
    prop_util = utility_values(proposed)
    gold_evidence = list(base.get("gold_evidence_sentence_ids", []))
    baseline_evidence = list(base.get("pred_evidence_sentence_ids", []))
    proposed_evidence = list(prop.get("pred_evidence_sentence_ids", []))
    evidence_ids = gold_evidence + baseline_evidence + proposed_evidence
    return {
        "seed": seed,
        "document_id": key[0],
        "pair_id": key[1],
        "head_text": base.get("head_text"),
        "tail_text": base.get("tail_text"),
        "gold_relation": base.get("gold_relation"),
        "baseline_relation": base.get("pred_relation"),
        "proposed_relation": prop.get("pred_relation"),
        "gold_novelty": base.get("gold_novelty"),
        "baseline_novelty": base.get("pred_novelty"),
        "proposed_novelty": prop.get("pred_novelty"),
        "gold_evidence_sentence_ids": gold_evidence,
        "baseline_evidence_sentence_ids": baseline_evidence,
        "proposed_evidence_sentence_ids": proposed_evidence,
        "baseline": {
            "relation_ok": relation_ok(base),
            "evidence_ok": evidence_ok(base),
            "novelty_ok": novelty_ok(base),
            "full_ok": full_ok(base),
            "evidence_f1": evidence_token_f1(base),
            **base_util,
        },
        "proposed": {
            "relation_ok": relation_ok(prop),
            "evidence_ok": evidence_ok(prop),
            "novelty_ok": novelty_ok(prop),
            "full_ok": full_ok(prop),
            "evidence_f1": evidence_token_f1(prop),
            **prop_util,
        },
        "deltas": {
            "full_ok": bool_score(full_ok(prop)) - bool_score(full_ok(base)),
            "relation_ok": bool_score(relation_ok(prop)) - bool_score(relation_ok(base)),
            "evidence_ok": bool_score(evidence_ok(prop)) - bool_score(evidence_ok(base)),
            "novelty_ok": bool_score(novelty_ok(prop)) - bool_score(novelty_ok(base)),
            "evidence_f1": evidence_token_f1(prop) - evidence_token_f1(base),
            "sufficiency_full": prop_util["sufficiency_full"] - base_util["sufficiency_full"],
            "necessity_full_drop": prop_util["necessity_full_drop"] - base_util["necessity_full_drop"],
            "utility_gain_full": prop_util["utility_gain_full"] - base_util["utility_gain_full"],
            "distractor_full": prop_util["distractor_full"] - base_util["distractor_full"],
        },
        "evidence_sentences": compact_sentences(context, evidence_ids),
    }


def summarize_subset(cases: list[dict[str, Any]]) -> dict[str, float | int]:
    total = len(cases)
    if not total:
        return {
            "n": 0,
            "baseline_joint_full": 0.0,
            "proposed_joint_full": 0.0,
            "joint_full_delta": 0.0,
            "baseline_sufficiency_full": 0.0,
            "proposed_sufficiency_full": 0.0,
            "sufficiency_delta": 0.0,
            "baseline_utility_gain_full": 0.0,
            "proposed_utility_gain_full": 0.0,
            "utility_gain_delta": 0.0,
        }
    baseline_joint = sum(bool_score(case["baseline"]["full_ok"]) for case in cases) / total
    proposed_joint = sum(bool_score(case["proposed"]["full_ok"]) for case in cases) / total
    baseline_sufficiency = sum(case["baseline"]["sufficiency_full"] for case in cases) / total
    proposed_sufficiency = sum(case["proposed"]["sufficiency_full"] for case in cases) / total
    baseline_utility_gain = sum(case["baseline"]["utility_gain_full"] for case in cases) / total
    proposed_utility_gain = sum(case["proposed"]["utility_gain_full"] for case in cases) / total
    return {
        "n": total,
        "baseline_joint_full": baseline_joint,
        "proposed_joint_full": proposed_joint,
        "joint_full_delta": proposed_joint - baseline_joint,
        "baseline_sufficiency_full": baseline_sufficiency,
        "proposed_sufficiency_full": proposed_sufficiency,
        "sufficiency_delta": proposed_sufficiency - baseline_sufficiency,
        "baseline_utility_gain_full": baseline_utility_gain,
        "proposed_utility_gain_full": proposed_utility_gain,
        "utility_gain_delta": proposed_utility_gain - baseline_utility_gain,
    }


def top_cases(cases: list[dict[str, Any]], key: str, top_k: int, reverse: bool = True) -> list[dict[str, Any]]:
    return sorted(cases, key=lambda case: case["deltas"].get(key, 0.0), reverse=reverse)[:top_k]


def analyze(
    comparisons: list[tuple[str, str, str]],
    context_index: dict[tuple[str, str], dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for seed, baseline_path, proposed_path in comparisons:
        for key, baseline, proposed in align_records(Path(baseline_path), Path(proposed_path)):
            cases.append(serialize_case(seed, key, baseline, proposed, context_index.get(key)))

    subsets = {
        "all": cases,
        "single_gold_evidence": [case for case in cases if len(case["gold_evidence_sentence_ids"]) == 1],
        "multi_gold_evidence": [case for case in cases if len(case["gold_evidence_sentence_ids"]) > 1],
        "v5_only_joint_correct": [
            case for case in cases if case["proposed"]["full_ok"] and not case["baseline"]["full_ok"]
        ],
        "baseline_only_joint_correct": [
            case for case in cases if case["baseline"]["full_ok"] and not case["proposed"]["full_ok"]
        ],
        "v5_utility_gain_improved": [case for case in cases if case["deltas"]["utility_gain_full"] > 0],
        "v5_sufficiency_improved": [case for case in cases if case["deltas"]["sufficiency_full"] > 0],
        "v5_novelty_fixed": [case for case in cases if case["deltas"]["novelty_ok"] > 0],
        "v5_evidence_fixed": [case for case in cases if case["deltas"]["evidence_ok"] > 0],
        "v5_relation_fixed": [case for case in cases if case["deltas"]["relation_ok"] > 0],
    }

    baseline_failure_modes = Counter()
    for case in subsets["v5_only_joint_correct"]:
        if not case["baseline"]["relation_ok"]:
            baseline_failure_modes["relation"] += 1
        if not case["baseline"]["evidence_ok"]:
            baseline_failure_modes["evidence"] += 1
        if not case["baseline"]["novelty_ok"]:
            baseline_failure_modes["novelty"] += 1

    proposed_failure_modes = Counter()
    for case in subsets["baseline_only_joint_correct"]:
        if not case["proposed"]["relation_ok"]:
            proposed_failure_modes["relation"] += 1
        if not case["proposed"]["evidence_ok"]:
            proposed_failure_modes["evidence"] += 1
        if not case["proposed"]["novelty_ok"]:
            proposed_failure_modes["novelty"] += 1

    return {
        "summary": {name: summarize_subset(rows) for name, rows in subsets.items()},
        "v5_only_joint_correct_baseline_failure_modes": dict(baseline_failure_modes),
        "baseline_only_joint_correct_v5_failure_modes": dict(proposed_failure_modes),
        "top_cases": {
            "v5_only_joint_correct": top_cases(subsets["v5_only_joint_correct"], "utility_gain_full", top_k),
            "baseline_only_joint_correct": top_cases(
                subsets["baseline_only_joint_correct"], "utility_gain_full", top_k, reverse=False
            ),
            "v5_utility_gain_improved": top_cases(subsets["v5_utility_gain_improved"], "utility_gain_full", top_k),
            "v5_sufficiency_improved": top_cases(subsets["v5_sufficiency_improved"], "sufficiency_full", top_k),
            "v5_novelty_fixed": top_cases(subsets["v5_novelty_fixed"], "full_ok", top_k),
            "v5_evidence_fixed": top_cases(subsets["v5_evidence_fixed"], "full_ok", top_k),
            "v5_relation_fixed": top_cases(subsets["v5_relation_fixed"], "full_ok", top_k),
        },
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_markdown(analysis: dict[str, Any]) -> str:
    lines = [
        "# Paper 2 Hard-Case Analysis",
        "",
        "## Subset Summary",
        "",
        "| subset | n | baseline joint | v5 joint | delta | baseline suff | v5 suff | suff delta | baseline utility gain | v5 utility gain | utility delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for subset, row in analysis["summary"].items():
        lines.append(
            "| {subset} | {n} | {bj} | {pj} | {jd} | {bs} | {ps} | {sd} | {bug} | {pug} | {ugd} |".format(
                subset=subset,
                n=row["n"],
                bj=fmt(row["baseline_joint_full"]),
                pj=fmt(row["proposed_joint_full"]),
                jd=fmt(row["joint_full_delta"]),
                bs=fmt(row["baseline_sufficiency_full"]),
                ps=fmt(row["proposed_sufficiency_full"]),
                sd=fmt(row["sufficiency_delta"]),
                bug=fmt(row["baseline_utility_gain_full"]),
                pug=fmt(row["proposed_utility_gain_full"]),
                ugd=fmt(row["utility_gain_delta"]),
            )
        )

    lines.extend(
        [
            "",
            "## Failure Modes",
            "",
            "Baseline failure modes among v5-only joint-correct cases:",
            "",
        ]
    )
    for name, count in analysis["v5_only_joint_correct_baseline_failure_modes"].items():
        lines.append(f"- {name}: {count}")
    lines.extend(["", "V5 failure modes among baseline-only joint-correct cases:", ""])
    for name, count in analysis["baseline_only_joint_correct_v5_failure_modes"].items():
        lines.append(f"- {name}: {count}")

    lines.extend(["", "## Top Cases", ""])
    for bucket, cases in analysis["top_cases"].items():
        lines.extend(
            [
                f"### {bucket}",
                "",
                "| seed | doc | pair | head | tail | gold relation | baseline relation | v5 relation | gold novelty | baseline novelty | v5 novelty | delta full | delta utility | evidence sentences |",
                "|---|---|---|---|---|---|---|---|---|---|---|---:|---:|---|",
            ]
        )
        for case in cases:
            evidence_text = "<br>".join(
                f"{row['sentence_id']}: {row['text']}" for row in case.get("evidence_sentences", [])
            )
            lines.append(
                "| {seed} | {doc} | {pair} | {head} | {tail} | {gold_rel} | {base_rel} | {prop_rel} | "
                "{gold_nov} | {base_nov} | {prop_nov} | {delta_full} | {delta_utility} | {evidence} |".format(
                    seed=case["seed"],
                    doc=case["document_id"],
                    pair=case["pair_id"],
                    head=str(case["head_text"]).replace("|", "/"),
                    tail=str(case["tail_text"]).replace("|", "/"),
                    gold_rel=case["gold_relation"],
                    base_rel=case["baseline_relation"],
                    prop_rel=case["proposed_relation"],
                    gold_nov=case["gold_novelty"],
                    base_nov=case["baseline_novelty"],
                    prop_nov=case["proposed_novelty"],
                    delta_full=fmt(case["deltas"]["full_ok"]),
                    delta_utility=fmt(case["deltas"]["utility_gain_full"]),
                    evidence=evidence_text.replace("|", "/"),
                )
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    context_index = build_context_index(args.dataset, args.dataset_root, args.split)
    analysis = analyze(args.comparison, context_index, args.top_k)
    rendered_json = json.dumps(analysis, indent=2, ensure_ascii=False)
    if args.output_json:
        Path(args.output_json).write_text(rendered_json, encoding="utf-8")
    if args.output_md:
        Path(args.output_md).write_text(render_markdown(analysis), encoding="utf-8")
    print(rendered_json)


if __name__ == "__main__":
    main()
