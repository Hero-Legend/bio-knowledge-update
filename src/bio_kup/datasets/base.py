from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

from bio_kup.schemas import CandidatePair, DocumentExample, Entity, PriorSnippet


class BaseDatasetAdapter(ABC):
    dataset_name: str

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @abstractmethod
    def load_split(self, split: str) -> list[DocumentExample]:
        raise NotImplementedError

    def _load_jsonl(self, path: Path) -> Iterable[dict]:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)

    def _build_example(self, item: dict) -> DocumentExample:
        entities = [
            Entity(
                entity_id=str(entity.get("entity_id", entity.get("id"))),
                text=str(entity["text"]),
                entity_type=str(entity.get("entity_type", entity.get("type"))),
                start=int(entity["start"]),
                end=int(entity["end"]),
            )
            for entity in item["entities"]
        ]
        pairs = [
            CandidatePair(
                head_id=str(pair["head_id"]),
                tail_id=str(pair["tail_id"]),
                relation_label=str(pair["relation_label"]),
                evidence_sentence_ids=list(pair.get("evidence_sentence_ids", [])),
                novelty_label=pair.get("novelty_label"),
                prior_snippets=[
                    PriorSnippet(
                        prior_pmid=str(prior.get("prior_pmid", prior.get("pmid", ""))),
                        prior_year=(
                            int(prior["prior_year"])
                            if prior.get("prior_year") is not None
                            else None
                        ),
                        prior_title=prior.get("prior_title"),
                        prior_text=str(prior["prior_text"]),
                        source_type=prior.get("source_type"),
                        retrieval_score=(
                            float(prior["retrieval_score"])
                            if prior.get("retrieval_score") is not None
                            else None
                        ),
                    )
                    for prior in pair.get("prior_snippets", [])
                    if prior.get("prior_text")
                ],
                consistency_label=pair.get("consistency_label"),
            )
            for pair in item["candidate_pairs"]
        ]
        return DocumentExample(
            document_id=str(item["document_id"]),
            document_text=str(item["document_text"]),
            sentences=list(item["sentences"]),
            entities=entities,
            candidate_pairs=pairs,
            dataset_name=self.dataset_name,
        )
