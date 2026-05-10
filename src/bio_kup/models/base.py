from __future__ import annotations

from abc import ABC, abstractmethod

from bio_kup.schemas import CandidatePair, DocumentExample, ModelOutput


class BaseModel(ABC):
    @abstractmethod
    def predict_pair(self, example: DocumentExample, pair: CandidatePair) -> ModelOutput:
        raise NotImplementedError
