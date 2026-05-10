from __future__ import annotations

from dataclasses import dataclass

from bio_kup.models.base import BaseModel
from bio_kup.schemas import CandidatePair, DocumentExample, ModelOutput


@dataclass
class EncoderBaselineModel(BaseModel):
    encoder_name: str
    relation_labels: list[str]
    novelty_labels: list[str]

    def predict_pair(self, example: DocumentExample, pair: CandidatePair) -> ModelOutput:
        del example, pair
        return ModelOutput(
            relation_label=self.relation_labels[0],
            evidence_sentence_ids=[],
            novelty_label=self.novelty_labels[0] if self.novelty_labels else None,
        )


@dataclass
class PipelineBaselineModel(BaseModel):
    encoder_name: str
    relation_labels: list[str]
    novelty_labels: list[str]

    def predict_pair(self, example: DocumentExample, pair: CandidatePair) -> ModelOutput:
        del example, pair
        return ModelOutput(
            relation_label=self.relation_labels[0],
            evidence_sentence_ids=[],
            novelty_label=self.novelty_labels[0] if self.novelty_labels else None,
        )
