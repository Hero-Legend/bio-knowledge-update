from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from bio_kup.preprocess import naive_sentence_split, sentence_spans, write_jsonl
from bio_kup.schemas import CandidatePair, DocumentExample, Entity


CHEMPROT_LABEL_MAP = {
    "CPR:3": "upregulator",
    "CPR:4": "downregulator",
    "CPR:5": "agonist",
    "CPR:6": "antagonist",
    "CPR:9": "substrate",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert ChemProt TSV files to normalized JSONL.")
    parser.add_argument("--input-root", required=True, help="Folder containing ChemProt split folders or TSV files.")
    parser.add_argument("--output-root", required=True, help="Folder to write normalized JSONL files.")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    return parser.parse_args()


def read_tsv(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.reader(handle, delimiter="\t"))


def resolve_split_files(input_root: Path, split: str) -> tuple[Path, Path, Path]:
    patterns = {
        "abstracts": [f"*{split}*abstracts*.tsv", f"*{split}*abstr*.tsv"],
        "entities": [f"*{split}*entities*.tsv"],
        "relations": [f"*{split}*relations*.tsv", f"*{split}*gold*.tsv"],
    }
    resolved = []
    for key in ("abstracts", "entities", "relations"):
        file_path = None
        for pattern in patterns[key]:
            matches = sorted(input_root.rglob(pattern))
            if matches:
                file_path = matches[0]
                break
        if file_path is None:
            raise FileNotFoundError(f"Could not find ChemProt {key} file for split '{split}' in {input_root}")
        resolved.append(file_path)
    return tuple(resolved)  # type: ignore[return-value]


def build_examples(
    abstracts_rows: list[list[str]],
    entity_rows: list[list[str]],
    relation_rows: list[list[str]],
) -> list[DocumentExample]:
    abstracts = {}
    for row in abstracts_rows:
        pmid, title, abstract = row[0], row[1], row[2] if len(row) > 2 else ""
        document_text = f"{title} {abstract}".strip()
        abstracts[pmid] = {
            "document_text": document_text,
            "sentences": naive_sentence_split(document_text),
        }

    entities_by_doc: dict[str, list[Entity]] = defaultdict(list)
    for row in entity_rows:
        pmid, term_id, entity_type, start, end, text = row[:6]
        entities_by_doc[pmid].append(
            Entity(
                entity_id=term_id,
                text=text,
                entity_type=entity_type,
                start=int(start),
                end=int(end),
            )
        )

    pairs_by_doc: dict[str, list[CandidatePair]] = defaultdict(list)
    for row in relation_rows:
        pmid, label = row[0], row[1]
        head = row[3].split(":", 1)[1]
        tail = row[4].split(":", 1)[1]
        relation_label = CHEMPROT_LABEL_MAP.get(label, label.lower())
        pairs_by_doc[pmid].append(
            CandidatePair(
                head_id=head,
                tail_id=tail,
                relation_label=relation_label,
                evidence_sentence_ids=[],
                novelty_label=None,
            )
        )

    examples: list[DocumentExample] = []
    for pmid, abstract_info in abstracts.items():
        sentences = abstract_info["sentences"]
        spans = sentence_spans(sentences)
        entities = entities_by_doc.get(pmid, [])
        entity_map = {entity.entity_id: entity for entity in entities}
        pairs = pairs_by_doc.get(pmid, [])
        for pair in pairs:
            head = entity_map.get(pair.head_id)
            tail = entity_map.get(pair.tail_id)
            if head is None or tail is None:
                continue
            pair.evidence_sentence_ids = []
            for sentence_index, (sent_start, sent_end) in enumerate(spans):
                head_in_sentence = head.start < sent_end and head.end > sent_start
                tail_in_sentence = tail.start < sent_end and tail.end > sent_start
                if head_in_sentence and tail_in_sentence:
                    pair.evidence_sentence_ids.append(sentence_index)
            if not pair.evidence_sentence_ids and sentences:
                pair.evidence_sentence_ids = [0]
        examples.append(
            DocumentExample(
                document_id=pmid,
                document_text=abstract_info["document_text"],
                sentences=sentences,
                entities=entities,
                candidate_pairs=pairs,
                dataset_name="chemprot",
            )
        )
    return examples


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    for split in args.splits:
        abstracts_file, entities_file, relations_file = resolve_split_files(input_root, split)
        examples = build_examples(
            read_tsv(abstracts_file),
            read_tsv(entities_file),
            read_tsv(relations_file),
        )
        write_jsonl(output_root / f"{split}.jsonl", examples)
        print(f"{split}: wrote {len(examples)} examples from {abstracts_file.parent}")


if __name__ == "__main__":
    main()
