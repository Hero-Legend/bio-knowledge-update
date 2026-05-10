from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from bio_kup.preprocess import write_jsonl
from bio_kup.schemas import CandidatePair, DocumentExample, Entity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert DDIExtraction 2013 XML files to normalized JSONL.")
    parser.add_argument("--input-root", required=True, help="Folder containing DDI XML split folders.")
    parser.add_argument("--output-root", required=True, help="Folder to write normalized JSONL files.")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    return parser.parse_args()


def parse_char_offset(raw_value: str) -> tuple[int, int]:
    first_span = raw_value.split(";")[0]
    start_str, end_str = first_span.split("-")
    return int(start_str), int(end_str) + 1


def parse_sentence(sentence_node: ET.Element, doc_id: str, sentence_index: int) -> DocumentExample:
    text = sentence_node.attrib["text"]
    entities = []
    for entity_node in sentence_node.findall("entity"):
        start, end = parse_char_offset(entity_node.attrib["charOffset"])
        entities.append(
            Entity(
                entity_id=entity_node.attrib["id"],
                text=entity_node.attrib["text"],
                entity_type=entity_node.attrib["type"],
                start=start,
                end=end,
            )
        )
    pairs = []
    for pair_node in sentence_node.findall("pair"):
        ddi_flag = pair_node.attrib.get("ddi", "false").lower() == "true"
        relation_label = pair_node.attrib.get("type", "association") if ddi_flag else "none"
        head_id = pair_node.attrib["e1"]
        tail_id = pair_node.attrib["e2"]
        entity_ids = {entity.entity_id: entity for entity in entities}
        evidence = [0] if ddi_flag else []
        if head_id in entity_ids and tail_id in entity_ids and not evidence:
            evidence = [0]
        pairs.append(
            CandidatePair(
                head_id=head_id,
                tail_id=tail_id,
                relation_label=relation_label,
                evidence_sentence_ids=evidence,
                novelty_label=None,
            )
        )

    return DocumentExample(
        document_id=f"{doc_id}:{sentence_index}",
        document_text=text,
        sentences=[text],
        entities=entities,
        candidate_pairs=pairs,
        dataset_name="ddi2013",
    )


def parse_xml_file(path: Path) -> list[DocumentExample]:
    tree = ET.parse(path)
    root = tree.getroot()
    examples: list[DocumentExample] = []
    for document_node in root.findall(".//document"):
        doc_id = document_node.attrib.get("id", path.stem)
        for sentence_index, sentence_node in enumerate(document_node.findall("sentence")):
            examples.append(parse_sentence(sentence_node, doc_id, sentence_index))
    return examples


def collect_split_examples(split_root: Path) -> list[DocumentExample]:
    examples: list[DocumentExample] = []
    for xml_file in sorted(split_root.rglob("*.xml")):
        examples.extend(parse_xml_file(xml_file))
    return examples


def find_split_dir(input_root: Path, split: str) -> Path:
    direct = input_root / split
    if direct.exists():
        return direct
    candidates = [path for path in input_root.iterdir() if path.is_dir() and split in path.name.lower()]
    if not candidates:
        raise FileNotFoundError(f"No DDI split directory found for '{split}' in {input_root}")
    return sorted(candidates)[0]


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    for split in args.splits:
        split_root = find_split_dir(input_root, split)
        examples = collect_split_examples(split_root)
        write_jsonl(output_root / f"{split}.jsonl", examples)
        print(f"{split}: wrote {len(examples)} examples from {split_root}")


if __name__ == "__main__":
    main()
