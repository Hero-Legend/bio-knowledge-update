from __future__ import annotations

from dataclasses import dataclass

from bio_kup.metrics import PredictionRecord, evidence_metrics, joint_metrics, novelty_metrics, relation_metrics
from bio_kup.schemas import DocumentExample


@dataclass
class ExperimentRunner:
    model: object

    def predict_dataset(self, examples: list[DocumentExample]) -> list[PredictionRecord]:
        records: list[PredictionRecord] = []
        for example in examples:
            for pair in example.candidate_pairs:
                prediction = self.model.predict_pair(example, pair)
                records.append(PredictionRecord(gold=pair, pred=prediction))
        return records

    def evaluate(self, examples: list[DocumentExample]) -> dict[str, float]:
        records = self.predict_dataset(examples)
        metrics = {}
        metrics.update(relation_metrics(records))
        metrics.update(evidence_metrics(records))
        metrics.update(novelty_metrics(records))
        metrics.update(joint_metrics(records))
        return metrics
