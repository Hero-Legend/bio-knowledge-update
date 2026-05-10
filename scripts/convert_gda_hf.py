from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd

from bio_kup.preprocess import write_jsonl
from bio_kup.schemas import CandidatePair, DocumentExample, Entity


SPLIT_MAP = {
    "train": "train",
    "dev": "validation",
    "validation": "validation",
    "test": "test",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert the HuggingFace DFKI-SLT/GDA parquet files to JSONL.")
    parser.add_argument("--input-root", required=True, help="Folder containing train/validation/test parquet files.")
    parser.add_argument("--output-root", required=True, help="Folder to write normalized JSONL files.")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    return parser.parse_args()


def safe_str(value: Any, fallback: str = "") -> str:
    if value is None:
        return fallback
    if isinstance(value, float) and math.isnan(value):
        return fallback
    text = str(value).strip()
    return text if text and text.lower() != "none" else fallback


def find_span(text: str, mention: str) -> tuple[int, int]:
    if not mention:
        return 0, 0
    start = text.lower().find(mention.lower())
    if start < 0:
        return 0, 0
    return start, start + len(mention)


def relation_label(raw_label: str) -> str:
    if raw_label.lower() == "negative":
        return "none"
    return raw_label.lower()


def build_example(row: Any, split: str, index: int) -> DocumentExample:
    sentence = safe_str(row.raw_sentence)
    gene_text = safe_str(row.gene_mention, safe_str(row.geneSymbol, "gene"))
    disease_text = safe_str(row.disease_mention, safe_str(row.diseaseName, "disease"))
    gene_id = f"gene:{safe_str(row.geneId, str(index))}"
    disease_id = f"disease:{safe_str(row.diseaseId, str(index))}"
    gene_start, gene_end = find_span(sentence, gene_text)
    disease_start, disease_end = find_span(sentence, disease_text)
    label = relation_label(safe_str(row.associationType, "Negative"))
    evidence_sentence_ids = [0] if label != "none" else []
    pmid = safe_str(row.pmid, str(index))

    return DocumentExample(
        document_id=f"{split}:{pmid}:{index}",
        document_text=sentence,
        sentences=[sentence],
        entities=[
            Entity(
                entity_id=gene_id,
                text=gene_text,
                entity_type="gene",
                start=gene_start,
                end=gene_end,
            ),
            Entity(
                entity_id=disease_id,
                text=disease_text,
                entity_type="disease",
                start=disease_start,
                end=disease_end,
            ),
        ],
        candidate_pairs=[
            CandidatePair(
                head_id=gene_id,
                tail_id=disease_id,
                relation_label=label,
                evidence_sentence_ids=evidence_sentence_ids,
                novelty_label=None,
            )
        ],
        dataset_name="gda",
    )


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        source_split = SPLIT_MAP[split]
        df = pd.read_parquet(input_root / f"{source_split}.parquet")
        examples = [build_example(row, split, index) for index, row in enumerate(df.itertuples(index=False))]
        write_jsonl(output_root / f"{split}.jsonl", examples)
        counts = df["associationType"].fillna("Negative").value_counts().to_dict()
        print(f"{split}: wrote {len(examples)} examples from {source_split}.parquet; labels={counts}")


if __name__ == "__main__":
    main()
