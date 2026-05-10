from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from bio_kup.registry import build_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a curator-style audit packet from multiple prediction files."
    )
    parser.add_argument(
        "--prediction",
        nargs=2,
        action="append",
        metavar=("NAME", "JSONL"),
        required=True,
        help="Named prediction file. Can be repeated.",
    )
    parser.add_argument("--dataset", default="biored")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-md", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def record_key(record: dict[str, Any]) -> tuple[str, str]:
    return str(record.get("document_id")), str(record.get("pair_id"))


def build_context_index(dataset: str, dataset_root: str, split: str) -> dict[tuple[str, str], dict[str, Any]]:
    adapter = build_dataset(dataset, Path(dataset_root) / dataset)
    documents = adapter.load_split(split)
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for document in documents:
        for pair_index, pair in enumerate(document.candidate_pairs):
            pair_id = f"{document.document_id}:{pair_index}"
            index[(document.document_id, pair_id)] = {
                "sentences": list(document.sentences),
                "gold_relation": pair.relation_label,
                "gold_evidence_sentence_ids": list(pair.evidence_sentence_ids),
                "gold_novelty": pair.novelty_label,
            }
    return index


def relation_ok(record: dict[str, Any] | None) -> bool:
    return bool(record) and record.get("gold_relation") == record.get("pred_relation")


def evidence_ok(record: dict[str, Any] | None) -> bool:
    return bool(record) and set(record.get("gold_evidence_sentence_ids", [])) == set(
        record.get("pred_evidence_sentence_ids", [])
    )


def novelty_ok(record: dict[str, Any] | None) -> bool:
    return bool(record) and record.get("gold_novelty") == record.get("pred_novelty")


def full_ok(record: dict[str, Any] | None) -> bool:
    return relation_ok(record) and evidence_ok(record) and novelty_ok(record)


def evidence_bucket(record: dict[str, Any]) -> str:
    count = len(record.get("gold_evidence_sentence_ids", []))
    if count <= 1:
        return "single"
    if count == 2:
        return "two"
    return "three_or_more"


def case_priority(
    key: tuple[str, str],
    predictions: dict[str, dict[tuple[str, str], dict[str, Any]]],
) -> tuple[int, str]:
    ours = predictions.get("evidence_first", {}).get(key)
    pipeline = predictions.get("pipeline", {}).get(key)
    qwen = predictions.get("qwen", {}).get(key)

    if full_ok(ours) and not full_ok(pipeline):
        return 0, "ours_correct_pipeline_wrong"
    if full_ok(ours) and qwen is not None and not full_ok(qwen):
        return 1, "ours_correct_llm_wrong"
    if ours is not None and relation_ok(ours) and not evidence_ok(ours):
        return 2, "partial_evidence_failure"
    if ours is not None and evidence_bucket(ours) == "three_or_more":
        return 3, "multi_evidence_case"
    return 4, "general_case"


def serialize_prediction(record: dict[str, Any] | None) -> dict[str, Any]:
    if not record:
        return {
            "pred_relation": None,
            "pred_evidence_sentence_ids": [],
            "pred_novelty": None,
            "relation_ok": False,
            "evidence_ok": False,
            "novelty_ok": False,
            "full_ok": False,
        }
    return {
        "pred_relation": record.get("pred_relation"),
        "pred_evidence_sentence_ids": record.get("pred_evidence_sentence_ids", []),
        "pred_novelty": record.get("pred_novelty"),
        "relation_ok": relation_ok(record),
        "evidence_ok": evidence_ok(record),
        "novelty_ok": novelty_ok(record),
        "full_ok": full_ok(record),
    }


def make_packet(
    named_paths: list[tuple[str, Path]],
    context_index: dict[tuple[str, str], dict[str, Any]],
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    predictions = {
        name: {record_key(record): record for record in load_jsonl(path)}
        for name, path in named_paths
    }
    common_keys = set(context_index)
    for model_records in predictions.values():
        common_keys &= set(model_records)

    rng = random.Random(seed)
    ordered = list(common_keys)
    rng.shuffle(ordered)
    ordered.sort(key=lambda key: case_priority(key, predictions)[0])
    selected = ordered[: min(sample_size, len(ordered))]

    packet: list[dict[str, Any]] = []
    for audit_id, key in enumerate(selected, start=1):
        context = context_index[key]
        reference_record = next(iter(predictions.values()))[key]
        _, reason = case_priority(key, predictions)
        row: dict[str, Any] = {
            "audit_id": audit_id,
            "selection_reason": reason,
            "document_id": key[0],
            "pair_id": key[1],
            "head_text": reference_record.get("head_text"),
            "head_type": reference_record.get("head_type"),
            "tail_text": reference_record.get("tail_text"),
            "tail_type": reference_record.get("tail_type"),
            "gold_relation": reference_record.get("gold_relation", context.get("gold_relation")),
            "gold_evidence_sentence_ids": reference_record.get(
                "gold_evidence_sentence_ids", context.get("gold_evidence_sentence_ids")
            ),
            "gold_novelty": reference_record.get("gold_novelty", context.get("gold_novelty")),
            "sentences": context["sentences"],
            "review_evidence_is_auditable": "",
            "review_novelty_is_plausible": "",
            "review_triage_usefulness_1_to_5": "",
            "review_notes": "",
        }
        for model_name, _ in named_paths:
            row[model_name] = serialize_prediction(predictions[model_name].get(key))
        packet.append(row)
    return packet


def sentence_text(sentences: list[str], ids: list[int]) -> str:
    parts = []
    for idx in ids:
        if isinstance(idx, int) and 0 <= idx < len(sentences):
            parts.append(f"[{idx}] {sentences[idx]}")
    return " ".join(parts)


def write_csv(packet: list[dict[str, Any]], path: Path, model_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "audit_id",
        "selection_reason",
        "document_id",
        "pair_id",
        "head_text",
        "head_type",
        "tail_text",
        "tail_type",
        "gold_relation",
        "gold_evidence_sentence_ids",
        "gold_evidence_text",
        "gold_novelty",
    ]
    for model_name in model_names:
        fieldnames.extend(
            [
                f"{model_name}_pred_relation",
                f"{model_name}_pred_evidence_sentence_ids",
                f"{model_name}_pred_evidence_text",
                f"{model_name}_pred_novelty",
                f"{model_name}_full_ok",
            ]
        )
    fieldnames.extend(
        [
            "review_evidence_is_auditable",
            "review_novelty_is_plausible",
            "review_triage_usefulness_1_to_5",
            "review_notes",
        ]
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in packet:
            row = {field: item.get(field, "") for field in fieldnames}
            row["gold_evidence_text"] = sentence_text(
                item["sentences"], item["gold_evidence_sentence_ids"]
            )
            for model_name in model_names:
                pred = item[model_name]
                pred_ids = pred["pred_evidence_sentence_ids"]
                row[f"{model_name}_pred_relation"] = pred["pred_relation"]
                row[f"{model_name}_pred_evidence_sentence_ids"] = pred_ids
                row[f"{model_name}_pred_evidence_text"] = sentence_text(item["sentences"], pred_ids)
                row[f"{model_name}_pred_novelty"] = pred["pred_novelty"]
                row[f"{model_name}_full_ok"] = pred["full_ok"]
            writer.writerow(row)


def write_md(packet: list[dict[str, Any]], path: Path, model_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Curator-Style Audit Packet", ""]
    for item in packet:
        lines.append(f"## Case {item['audit_id']}: {item['selection_reason']}")
        lines.append("")
        lines.append(
            f"- Pair: {item['head_text']} ({item['head_type']}) -> "
            f"{item['tail_text']} ({item['tail_type']})"
        )
        lines.append(f"- Gold relation: {item['gold_relation']}")
        lines.append(f"- Gold novelty: {item['gold_novelty']}")
        lines.append(
            f"- Gold evidence: {sentence_text(item['sentences'], item['gold_evidence_sentence_ids'])}"
        )
        lines.append("")
        for model_name in model_names:
            pred = item[model_name]
            lines.append(
                f"- {model_name}: relation={pred['pred_relation']}; "
                f"novelty={pred['pred_novelty']}; full_ok={pred['full_ok']}; "
                f"evidence={sentence_text(item['sentences'], pred['pred_evidence_sentence_ids'])}"
            )
        lines.append("")
        lines.append("Reviewer fields: evidence auditable = ; novelty plausible = ; usefulness 1-5 = ; notes =")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    named_paths = [(name, Path(path)) for name, path in args.prediction]
    context_index = build_context_index(args.dataset, args.dataset_root, args.split)
    packet = make_packet(named_paths, context_index, args.sample_size, args.seed)

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(packet, Path(args.output_csv), [name for name, _ in named_paths])
    write_md(packet, Path(args.output_md), [name for name, _ in named_paths])
    print(json.dumps({"cases": len(packet), "output_json": str(output_json)}, indent=2))


if __name__ == "__main__":
    main()
