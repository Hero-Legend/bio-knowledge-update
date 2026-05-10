from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from bio_kup.metrics import PredictionRecord, evidence_metrics, joint_metrics, novelty_metrics, relation_metrics
from bio_kup.schemas import CandidatePair, ModelOutput

RELATION_FAMILY = ("Association", "Positive_Correlation", "Negative_Correlation")
POSITIVE_CUES = (
    "increase",
    "increased",
    "increases",
    "enhance",
    "enhanced",
    "enhances",
    "promote",
    "promotes",
    "promoted",
    "stimulate",
    "stimulates",
    "stimulated",
    "induce",
    "induces",
    "induced",
    "upregulat",
    "elevated",
    "higher",
    "activation",
)
NEGATIVE_CUES = (
    "decrease",
    "decreased",
    "decreases",
    "reduce",
    "reduced",
    "reduces",
    "suppress",
    "suppressed",
    "suppresses",
    "inhibit",
    "inhibited",
    "inhibits",
    "downregulat",
    "lower",
    "attenuat",
    "repress",
    "block",
    "blocks",
    "blocked",
)
ASSOCIATION_CUES = (
    "associate",
    "associated",
    "association",
    "correlat",
    "linked",
    "relationship",
)


@dataclass(slots=True)
class CalibrationDecision:
    original_relation: str
    calibrated_relation: str
    changed: bool
    positive_cues: int
    negative_cues: int
    association_cues: int
    family_gap: float
    evidence_text: str


def load_evidence_text(record: dict[str, Any], context: dict[str, Any] | None) -> str:
    if not context:
        return ""
    sentences = context.get("sentences", [])
    if not sentences:
        return ""

    evidence_ids = list(record.get("pred_evidence_sentence_ids", []))
    if not evidence_ids:
        evidence_scores = record.get("evidence_scores", {})
        ranked = sorted(
            ((int(index), float(score)) for index, score in evidence_scores.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        evidence_ids = [index for index, _ in ranked[:2]]

    selected = [sentences[index] for index in evidence_ids if 0 <= index < len(sentences)]
    return " ".join(selected).lower()


def count_cues(text: str, cues: tuple[str, ...]) -> int:
    return sum(text.count(cue) for cue in cues)


def calibrate_relation_record(
    record: dict[str, Any],
    context: dict[str, Any] | None,
    family_margin: float = 0.12,
    polarity_bias: float = 0.04,
    association_bias: float = 0.04,
) -> tuple[dict[str, Any], CalibrationDecision]:
    calibrated = deepcopy(record)
    original_relation = str(record.get("pred_relation"))
    relation_scores = {
        label: float(score) for label, score in dict(record.get("relation_scores", {})).items()
    }

    if original_relation not in RELATION_FAMILY:
        return calibrated, CalibrationDecision(
            original_relation=original_relation,
            calibrated_relation=original_relation,
            changed=False,
            positive_cues=0,
            negative_cues=0,
            association_cues=0,
            family_gap=0.0,
            evidence_text="",
        )

    family_scores = {label: relation_scores.get(label, 0.0) for label in RELATION_FAMILY}
    ranked_family = sorted(family_scores.items(), key=lambda item: item[1], reverse=True)
    top_score = ranked_family[0][1]
    second_score = ranked_family[1][1]
    family_gap = top_score - second_score

    evidence_text = load_evidence_text(record, context)
    positive_cues = count_cues(evidence_text, POSITIVE_CUES)
    negative_cues = count_cues(evidence_text, NEGATIVE_CUES)
    association_cues = count_cues(evidence_text, ASSOCIATION_CUES)

    adjusted_scores = dict(family_scores)
    if positive_cues > negative_cues:
        boost = polarity_bias * min(3, positive_cues - negative_cues)
        adjusted_scores["Positive_Correlation"] += boost
        adjusted_scores["Negative_Correlation"] -= boost
        adjusted_scores["Association"] -= association_bias * 0.5
    elif negative_cues > positive_cues:
        boost = polarity_bias * min(3, negative_cues - positive_cues)
        adjusted_scores["Negative_Correlation"] += boost
        adjusted_scores["Positive_Correlation"] -= boost
        adjusted_scores["Association"] -= association_bias * 0.5
    elif association_cues > 0:
        adjusted_scores["Association"] += association_bias * min(2, association_cues)

    calibrated_relation = max(adjusted_scores.items(), key=lambda item: item[1])[0]
    if calibrated_relation != original_relation and family_gap > family_margin and association_cues == 0:
        # Keep high-confidence predictions unchanged unless evidence text provides a clear cue.
        if positive_cues == negative_cues:
            calibrated_relation = original_relation

    if calibrated_relation != original_relation:
        calibrated["pred_relation"] = calibrated_relation
        relation_scores[calibrated_relation] = max(
            relation_scores.get(calibrated_relation, adjusted_scores[calibrated_relation]),
            adjusted_scores[calibrated_relation],
        )
        calibrated["relation_scores"] = relation_scores

    return calibrated, CalibrationDecision(
        original_relation=original_relation,
        calibrated_relation=calibrated_relation,
        changed=calibrated_relation != original_relation,
        positive_cues=positive_cues,
        negative_cues=negative_cues,
        association_cues=association_cues,
        family_gap=family_gap,
        evidence_text=evidence_text,
    )


def record_to_prediction(record: dict[str, Any]) -> PredictionRecord:
    return PredictionRecord(
        gold=CandidatePair(
            head_id=str(record.get("head_id")),
            tail_id=str(record.get("tail_id")),
            relation_label=str(record.get("gold_relation")),
            evidence_sentence_ids=list(record.get("gold_evidence_sentence_ids", [])),
            novelty_label=record.get("gold_novelty"),
        ),
        pred=ModelOutput(
            relation_label=str(record.get("pred_relation")),
            evidence_sentence_ids=list(record.get("pred_evidence_sentence_ids", [])),
            novelty_label=record.get("pred_novelty"),
            relation_scores={k: float(v) for k, v in dict(record.get("relation_scores", {})).items()},
            evidence_scores={int(k): float(v) for k, v in dict(record.get("evidence_scores", {})).items()},
            novelty_scores={k: float(v) for k, v in dict(record.get("novelty_scores", {})).items()},
        ),
        document_id=record.get("document_id"),
        pair_id=record.get("pair_id"),
        dataset_name=record.get("dataset_name"),
        head_text=record.get("head_text"),
        tail_text=record.get("tail_text"),
        head_type=record.get("head_type"),
        tail_type=record.get("tail_type"),
    )


def compute_metrics_from_jsonl(records: list[dict[str, Any]]) -> dict[str, float]:
    prediction_records = [record_to_prediction(record) for record in records]
    metrics: dict[str, float] = {}
    metrics.update(relation_metrics(prediction_records))
    metrics.update(evidence_metrics(prediction_records))
    metrics.update(novelty_metrics(prediction_records))
    metrics.update(joint_metrics(prediction_records))
    return metrics
