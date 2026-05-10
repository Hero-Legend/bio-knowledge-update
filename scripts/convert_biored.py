from __future__ import annotations

import argparse
from pathlib import Path

from bio_kup.preprocess import naive_sentence_split, write_jsonl
from bio_kup.schemas import CandidatePair, DocumentExample, Entity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert BioRED raw PubTator-style files to normalized JSONL.")
    parser.add_argument("--input-root", required=True, help="Folder containing BioRED raw files.")
    parser.add_argument("--output-root", required=True, help="Folder to write normalized JSONL files.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "dev", "test"],
        help="Expected split names. Script searches for filenames containing the split name.",
    )
    return parser.parse_args()


def parse_entity(parts: list[str]) -> Entity:
    return Entity(
        entity_id=str(parts[-1]),
        text=str(parts[3]),
        entity_type=str(parts[4]),
        start=int(parts[1]),
        end=int(parts[2]),
    )


def parse_relation(parts: list[str]) -> CandidatePair:
    relation_label = str(parts[1])
    head_id = ""
    tail_id = ""
    novelty_label = "background"
    extra = list(parts[2:])
    for value in extra:
        lower = value.lower()
        if lower.startswith("arg1:"):
            head_id = value.split(":", 1)[1]
        elif lower.startswith("arg2:"):
            tail_id = value.split(":", 1)[1]
        elif lower in {"novel", "background"}:
            novelty_label = lower
    if not head_id and len(extra) >= 2:
        head_id = str(extra[0])
        tail_id = str(extra[1])
    return CandidatePair(
        head_id=head_id,
        tail_id=tail_id,
        relation_label=relation_label,
        evidence_sentence_ids=[],
        novelty_label=novelty_label,
    )


def parse_pubtator_file(path: Path) -> list[DocumentExample]:
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    examples: list[DocumentExample] = []
    for block in blocks:
        if not block.strip():
            continue
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        title = ""
        abstract = ""
        entities: list[Entity] = []
        pairs: list[CandidatePair] = []
        document_id = None
        for line in lines:
            if "|t|" in line:
                document_id, title = line.split("|t|", 1)
                continue
            if "|a|" in line:
                document_id, abstract = line.split("|a|", 1)
                continue
            parts = line.split("\t")
            if len(parts) >= 6 and parts[1].isdigit() and parts[2].isdigit():
                entities.append(parse_entity(parts))
            elif len(parts) >= 4:
                pairs.append(parse_relation(parts))

        if document_id is None:
            continue

        document_text = f"{title} {abstract}".strip()
        sentences = naive_sentence_split(document_text)
        entity_by_id = {entity.entity_id: entity for entity in entities}
        for pair in pairs:
            if pair.head_id in entity_by_id and pair.tail_id in entity_by_id:
                head = entity_by_id[pair.head_id]
                tail = entity_by_id[pair.tail_id]
                evidence_sentence_ids = []
                for index, sentence in enumerate(sentences):
                    if head.text in sentence and tail.text in sentence:
                        evidence_sentence_ids.append(index)
                if not evidence_sentence_ids and sentences:
                    evidence_sentence_ids = [0]
                pair.evidence_sentence_ids = evidence_sentence_ids

        examples.append(
            DocumentExample(
                document_id=document_id,
                document_text=document_text,
                sentences=sentences,
                entities=entities,
                candidate_pairs=pairs,
                dataset_name="biored",
            )
        )
    return examples


def find_split_file(input_root: Path, split: str) -> Path:
    split_lower = split.lower()
    candidates = sorted(path for path in input_root.iterdir() if split_lower in path.name.lower())
    if not candidates:
        raise FileNotFoundError(f"No BioRED file found for split '{split}' in {input_root}")
    candidates.sort(
        key=lambda path: (
            ".pubtator" not in path.name.lower(),
            ".txt" not in path.name.lower(),
            path.name.lower(),
        )
    )
    return candidates[0]


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    for split in args.splits:
        source_file = find_split_file(input_root, split)
        examples = parse_pubtator_file(source_file)
        write_jsonl(output_root / f"{split}.jsonl", examples)
        print(f"{split}: wrote {len(examples)} examples from {source_file.name}")


if __name__ == "__main__":
    main()
