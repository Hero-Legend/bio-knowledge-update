from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from bio_kup.preprocess import write_jsonl
from bio_kup.schemas import CandidatePair, DocumentExample, Entity


ENTITY_PATTERN = re.compile(r"BC6(?:ENT[A-Z]+|OTHER)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert simplified ChemProt TSV files to normalized JSONL.")
    parser.add_argument("--input-root", required=True, help="Folder containing train.tsv/dev.tsv/test.tsv.")
    parser.add_argument("--output-root", required=True, help="Folder to write normalized JSONL files.")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def normalize_label(raw_label: str) -> str:
    raw = raw_label.strip()
    return "none" if raw == "0" else f"chemprot_{raw}"


def infer_entity_type(token: str) -> str:
    if token == "BC6ENTG":
        return "Gene"
    if token == "BC6ENTC":
        return "Chemical"
    return "Other"


def build_entities(sentence: str) -> list[Entity]:
    entities = []
    for idx, match in enumerate(ENTITY_PATTERN.finditer(sentence), start=1):
        token = match.group(0)
        entities.append(
            Entity(
                entity_id=f"E{idx}",
                text=token,
                entity_type=infer_entity_type(token),
                start=match.start(),
                end=match.end(),
            )
        )
        if len(entities) == 2:
            break
    return entities


def convert_row(row: dict[str, str], row_index: int, split: str) -> DocumentExample | None:
    sentence = row["sentence"]
    entities = build_entities(sentence)
    if len(entities) < 2:
        return None
    pair = CandidatePair(
        head_id=entities[0].entity_id,
        tail_id=entities[1].entity_id,
        relation_label=normalize_label(row["label"]),
        evidence_sentence_ids=[0],
        novelty_label=None,
    )
    return DocumentExample(
        document_id=f"chemprot-{split}-{row_index}",
        document_text=sentence,
        sentences=[sentence],
        entities=entities,
        candidate_pairs=[pair],
        dataset_name="chemprot",
    )


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    for split in args.splits:
        path = input_root / f"{split}.tsv"
        rows = read_tsv(path)
        examples = [
            example
            for idx, row in enumerate(rows)
            if (example := convert_row(row, idx, split)) is not None
        ]
        write_jsonl(output_root / f"{split}.jsonl", examples)
        print(f"{split}: wrote {len(examples)} examples from {path}")


if __name__ == "__main__":
    main()
