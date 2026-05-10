from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from bio_kup.preprocess import naive_sentence_split, sentence_spans, write_jsonl
from bio_kup.schemas import CandidatePair, DocumentExample, Entity


@dataclass
class Mention:
    start: int
    end: int
    text: str
    entity_type: str
    concept_id: str


@dataclass
class CDRDocument:
    pmid: str
    title: str = ""
    abstract: str = ""
    mentions: list[Mention] | None = None
    cid_relations: set[tuple[str, str]] | None = None

    def __post_init__(self) -> None:
        if self.mentions is None:
            self.mentions = []
        if self.cid_relations is None:
            self.cid_relations = set()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert BC5CDR PubTator files into the normalized Bio-KUP JSONL format."
    )
    parser.add_argument(
        "--input-root",
        required=True,
        help="Folder containing CDR_TrainingSet/DevelopmentSet/TestSet PubTator files.",
    )
    parser.add_argument("--output-root", required=True, help="Folder to write normalized JSONL files.")
    return parser.parse_args()


def find_split_file(input_root: Path, split: str) -> Path:
    aliases = {
        "train": ["Training", "Train", "training", "train"],
        "dev": ["Development", "Dev", "development", "dev"],
        "test": ["Test", "test"],
    }
    patterns = []
    for alias in aliases[split]:
        patterns.extend(
            [
                f"*{alias}*PubTator*.txt",
                f"*{alias}*PubTator*",
                f"*{alias}*.PubTator.txt",
            ]
        )
    for pattern in patterns:
        matches = sorted(input_root.rglob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find BC5CDR PubTator file for split '{split}' in {input_root}")


def normalize_concept_id(raw_id: str) -> str:
    # BC5CDR may use multiple identifiers separated by '|'. Keep the full string
    # for alias matching, but put the stable first ID first for pair keys.
    parts = [part.strip() for part in raw_id.replace(",", "|").split("|") if part.strip()]
    return "|".join(parts) if parts else raw_id.strip()


def parse_pubtator(path: Path) -> list[CDRDocument]:
    documents: list[CDRDocument] = []
    current: CDRDocument | None = None

    def finish_current() -> None:
        nonlocal current
        if current is not None:
            documents.append(current)
            current = None

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                finish_current()
                continue
            if "|t|" in line:
                finish_current()
                pmid, title = line.split("|t|", 1)
                current = CDRDocument(pmid=pmid, title=title)
                continue
            if "|a|" in line:
                pmid, abstract = line.split("|a|", 1)
                if current is None:
                    current = CDRDocument(pmid=pmid)
                current.abstract = abstract
                continue
            if current is None:
                continue
            fields = line.split("\t")
            if len(fields) >= 6 and fields[1].isdigit() and fields[2].isdigit():
                _, start, end, text, entity_type, concept_id = fields[:6]
                if entity_type not in {"Chemical", "Disease"}:
                    continue
                current.mentions.append(
                    Mention(
                        start=int(start),
                        end=int(end),
                        text=text,
                        entity_type=entity_type,
                        concept_id=normalize_concept_id(concept_id),
                    )
                )
            elif len(fields) >= 4 and fields[1] == "CID":
                _, _, chemical_id, disease_id = fields[:4]
                current.cid_relations.add(
                    (normalize_concept_id(chemical_id), normalize_concept_id(disease_id))
                )
    finish_current()
    return documents


def first_id(concept_id: str) -> str:
    return concept_id.split("|", 1)[0]


def concept_aliases(concept_id: str) -> set[str]:
    return {part.strip() for part in concept_id.split("|") if part.strip()}


def ids_match(left: str, right: str) -> bool:
    return bool(concept_aliases(left) & concept_aliases(right))


def relation_is_positive(
    chemical_id: str,
    disease_id: str,
    cid_relations: set[tuple[str, str]],
) -> bool:
    return any(ids_match(chemical_id, chem) and ids_match(disease_id, dis) for chem, dis in cid_relations)


def mention_sentence_ids(mentions: list[Mention], spans: list[tuple[int, int]]) -> set[int]:
    ids: set[int] = set()
    for mention in mentions:
        for index, (start, end) in enumerate(spans):
            if mention.start < end and mention.end > start:
                ids.add(index)
    return ids


def pair_evidence(
    chemical_mentions: list[Mention],
    disease_mentions: list[Mention],
    spans: list[tuple[int, int]],
) -> list[int]:
    chemical_sentences = mention_sentence_ids(chemical_mentions, spans)
    disease_sentences = mention_sentence_ids(disease_mentions, spans)
    shared = sorted(chemical_sentences & disease_sentences)
    if shared:
        return shared[:3]
    if chemical_sentences and disease_sentences:
        best_pair = min(
            ((chem_id, dis_id) for chem_id in chemical_sentences for dis_id in disease_sentences),
            key=lambda pair: abs(pair[0] - pair[1]),
        )
        return sorted(set(best_pair))
    union = sorted(chemical_sentences | disease_sentences)
    return union[:1]


def build_example(document: CDRDocument) -> DocumentExample:
    text = f"{document.title} {document.abstract}".strip()
    sentences = naive_sentence_split(text)
    spans = sentence_spans(sentences)

    mentions_by_concept: dict[str, list[Mention]] = defaultdict(list)
    for mention in document.mentions or []:
        mentions_by_concept[mention.concept_id].append(mention)

    entities: list[Entity] = []
    for concept_id, mentions in sorted(mentions_by_concept.items()):
        representative = sorted(mentions, key=lambda item: (item.start, item.end))[0]
        entities.append(
            Entity(
                entity_id=concept_id,
                text=representative.text,
                entity_type=representative.entity_type.lower(),
                start=representative.start,
                end=representative.end,
            )
        )

    chemicals = [entity for entity in entities if entity.entity_type == "chemical"]
    diseases = [entity for entity in entities if entity.entity_type == "disease"]
    candidate_pairs: list[CandidatePair] = []
    for chemical in chemicals:
        for disease in diseases:
            positive = relation_is_positive(
                chemical.entity_id,
                disease.entity_id,
                document.cid_relations or set(),
            )
            evidence = (
                pair_evidence(
                    mentions_by_concept[chemical.entity_id],
                    mentions_by_concept[disease.entity_id],
                    spans,
                )
                if positive
                else []
            )
            candidate_pairs.append(
                CandidatePair(
                    head_id=chemical.entity_id,
                    tail_id=disease.entity_id,
                    relation_label="CID" if positive else "none",
                    evidence_sentence_ids=evidence,
                    novelty_label=None,
                )
            )

    return DocumentExample(
        document_id=document.pmid,
        document_text=text,
        sentences=sentences,
        entities=entities,
        candidate_pairs=candidate_pairs,
        dataset_name="cdr",
    )


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    for split in ("train", "dev", "test"):
        split_file = find_split_file(input_root, split)
        examples = [build_example(document) for document in parse_pubtator(split_file)]
        write_jsonl(output_root / f"{split}.jsonl", examples)
        pair_count = sum(len(example.candidate_pairs) for example in examples)
        positive_count = sum(
            pair.relation_label != "none"
            for example in examples
            for pair in example.candidate_pairs
        )
        print(
            f"{split}: wrote {len(examples)} documents, {pair_count} pairs, "
            f"{positive_count} positives from {split_file}"
        )


if __name__ == "__main__":
    main()
