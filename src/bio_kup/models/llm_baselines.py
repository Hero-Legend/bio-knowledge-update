from __future__ import annotations

from dataclasses import dataclass

from bio_kup.models.base import BaseModel
from bio_kup.schemas import CandidatePair, DocumentExample, ModelOutput


@dataclass
class LLMBaselineModel(BaseModel):
    model_name: str
    mode: str
    relation_labels: list[str]
    novelty_labels: list[str]

    def build_prompt(self, example: DocumentExample, pair: CandidatePair) -> str:
        head = next(entity for entity in example.entities if entity.entity_id == pair.head_id)
        tail = next(entity for entity in example.entities if entity.entity_id == pair.tail_id)
        return (
            f"Document:\n{example.document_text}\n\n"
            f"Entity 1: {head.text} ({head.entity_type})\n"
            f"Entity 2: {tail.text} ({tail.entity_type})\n"
            "Return relation label, evidence sentence ids, and novelty label."
        )

    def predict_pair(self, example: DocumentExample, pair: CandidatePair) -> ModelOutput:
        _prompt = self.build_prompt(example, pair)
        return ModelOutput(
            relation_label=self.relation_labels[0],
            evidence_sentence_ids=[],
            novelty_label=self.novelty_labels[0] if self.novelty_labels else None,
        )
