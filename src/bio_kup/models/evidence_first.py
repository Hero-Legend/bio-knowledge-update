from __future__ import annotations

from dataclasses import dataclass

from bio_kup.models.base import BaseModel
from bio_kup.schemas import CandidatePair, DocumentExample, ModelOutput


@dataclass
class EvidenceFirstModel(BaseModel):
    encoder_name: str
    relation_labels: list[str]
    novelty_labels: list[str]
    use_knowledge: bool = False
    use_evidence_summary: bool = True
    use_pair_embedding: bool = True
    max_evidence_sentences: int = 3

    def select_evidence(self, example: DocumentExample, pair: CandidatePair) -> list[int]:
        del pair
        top_k = min(self.max_evidence_sentences, len(example.sentences))
        return list(range(top_k))

    def predict_relation(
        self, example: DocumentExample, pair: CandidatePair, evidence_sentence_ids: list[int]
    ) -> str:
        del example, pair, evidence_sentence_ids
        return self.relation_labels[0]

    def predict_novelty(
        self, example: DocumentExample, pair: CandidatePair, evidence_sentence_ids: list[int]
    ) -> str | None:
        del example, pair, evidence_sentence_ids
        return self.novelty_labels[0] if self.novelty_labels else None

    def predict_pair(self, example: DocumentExample, pair: CandidatePair) -> ModelOutput:
        evidence_sentence_ids = self.select_evidence(example, pair)
        relation_label = self.predict_relation(example, pair, evidence_sentence_ids)
        novelty_label = self.predict_novelty(example, pair, evidence_sentence_ids)
        return ModelOutput(
            relation_label=relation_label,
            evidence_sentence_ids=evidence_sentence_ids,
            novelty_label=novelty_label,
        )
