from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from bio_kup.schemas import CandidatePair, ModelOutput


@dataclass(slots=True)
class PredictionRecord:
    gold: CandidatePair
    pred: ModelOutput
    document_id: str | None = None
    pair_id: str | None = None
    dataset_name: str | None = None
    head_text: str | None = None
    tail_text: str | None = None
    head_type: str | None = None
    tail_type: str | None = None
    gold_consistency: str | None = None
    pred_consistency: str | None = None
    consistency_scores: dict[str, float] | None = None
    prior_snippets: list[dict[str, object]] | None = None


@dataclass(slots=True)
class UtilityPredictionRecord:
    base: PredictionRecord
    evidence_only: PredictionRecord | None = None
    evidence_dropped: PredictionRecord | None = None
    distractor_only: PredictionRecord | None = None


def _relation_ok(record: PredictionRecord) -> bool:
    return record.gold.relation_label == record.pred.relation_label


def _evidence_ok(record: PredictionRecord) -> bool:
    return set(record.gold.evidence_sentence_ids) == set(record.pred.evidence_sentence_ids)


def _novelty_present(record: PredictionRecord) -> bool:
    return record.gold.novelty_label is not None


def _novelty_ok(record: PredictionRecord) -> bool:
    return _novelty_present(record) and record.gold.novelty_label == record.pred.novelty_label


def _full_ok(record: PredictionRecord) -> bool:
    return _relation_ok(record) and _evidence_ok(record) and _novelty_ok(record)


def _accuracy(records: list[PredictionRecord], predicate) -> float:
    if not records:
        return 0.0
    return sum(int(predicate(record)) for record in records) / len(records)


def _novelty_accuracy(records: list[PredictionRecord]) -> float:
    filtered = [record for record in records if _novelty_present(record)]
    if not filtered:
        return 0.0
    return sum(int(_novelty_ok(record)) for record in filtered) / len(filtered)


def relation_metrics(records: list[PredictionRecord]) -> dict[str, float]:
    if not records:
        return {
            "relation_precision": 0.0,
            "relation_recall": 0.0,
            "relation_f1": 0.0,
        }
    gold = [record.gold.relation_label for record in records]
    pred = [record.pred.relation_label for record in records]
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, pred, average="macro", zero_division=0
    )
    return {
        "relation_precision": float(precision),
        "relation_recall": float(recall),
        "relation_f1": float(f1),
    }


def novelty_metrics(records: list[PredictionRecord]) -> dict[str, float]:
    filtered = [record for record in records if record.gold.novelty_label is not None]
    if not filtered:
        return {}
    gold = [str(record.gold.novelty_label) for record in filtered]
    pred = [str(record.pred.novelty_label) for record in filtered]
    return {
        "novelty_accuracy": float(accuracy_score(gold, pred)),
        "novelty_macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
    }


def evidence_metrics(records: list[PredictionRecord]) -> dict[str, float]:
    if not records:
        return {
            "evidence_precision": 0.0,
            "evidence_recall": 0.0,
            "evidence_f1": 0.0,
            "evidence_exact_match": 0.0,
        }
    true_positive = 0
    predicted_total = 0
    gold_total = 0
    exact_match = 0

    for record in records:
        gold_set = set(record.gold.evidence_sentence_ids)
        pred_set = set(record.pred.evidence_sentence_ids)
        true_positive += len(gold_set & pred_set)
        predicted_total += len(pred_set)
        gold_total += len(gold_set)
        if gold_set == pred_set:
            exact_match += 1

    precision = true_positive / predicted_total if predicted_total else 0.0
    recall = true_positive / gold_total if gold_total else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0

    return {
        "evidence_precision": precision,
        "evidence_recall": recall,
        "evidence_f1": f1,
        "evidence_exact_match": exact_match / len(records) if records else 0.0,
    }


def joint_metrics(records: list[PredictionRecord]) -> dict[str, float]:
    if not records:
        return {
            "joint_relation": 0.0,
            "joint_relation_evidence": 0.0,
            "joint_relation_novelty": 0.0,
            "joint_full": 0.0,
        }
    total = len(records)
    relation_correct = 0
    relation_evidence_correct = 0
    relation_novelty_correct = 0
    full_correct = 0
    novelty_total = 0

    for record in records:
        relation_ok = record.gold.relation_label == record.pred.relation_label
        evidence_ok = set(record.gold.evidence_sentence_ids) == set(record.pred.evidence_sentence_ids)
        has_novelty = record.gold.novelty_label is not None
        novelty_ok = record.gold.novelty_label == record.pred.novelty_label if has_novelty else False
        relation_correct += int(relation_ok)
        relation_evidence_correct += int(relation_ok and evidence_ok)
        if has_novelty:
            novelty_total += 1
            relation_novelty_correct += int(relation_ok and novelty_ok)
            full_correct += int(relation_ok and evidence_ok and novelty_ok)

    return {
        "joint_relation": relation_correct / total,
        "joint_relation_evidence": relation_evidence_correct / total,
        "joint_relation_novelty": relation_novelty_correct / novelty_total if novelty_total else 0.0,
        "joint_full": full_correct / novelty_total if novelty_total else 0.0,
    }


def consistency_metrics(records: list[PredictionRecord]) -> dict[str, float]:
    filtered = [
        record
        for record in records
        if record.gold_consistency in {"consistent", "conflicting"}
        and record.pred_consistency in {"consistent", "conflicting"}
    ]
    if not filtered:
        return {}
    gold = [str(record.gold_consistency) for record in filtered]
    pred = [str(record.pred_consistency) for record in filtered]
    labels = ["consistent", "conflicting"]
    _, _, per_label_f1, _ = precision_recall_fscore_support(
        gold,
        pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    metrics = {
        "consistency_accuracy": float(accuracy_score(gold, pred)),
        "consistency_macro_f1": float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)),
        "consistent_f1": float(per_label_f1[0]),
        "conflict_f1": float(per_label_f1[1]),
    }
    conflict_records = [record for record in filtered if record.gold_consistency == "conflicting"]
    consistent_records = [record for record in filtered if record.gold_consistency == "consistent"]
    if conflict_records:
        metrics["conflict_subset_joint_full"] = joint_metrics(conflict_records)["joint_full"]
    if consistent_records:
        metrics["consistent_subset_joint_full"] = joint_metrics(consistent_records)["joint_full"]
    return metrics


def utility_metrics(records: list[UtilityPredictionRecord]) -> dict[str, float]:
    if not records:
        return {}

    base_records = [record.base for record in records]
    evidence_only_records = [record.evidence_only for record in records if record.evidence_only is not None]
    dropped_records = [record.evidence_dropped for record in records if record.evidence_dropped is not None]
    distractor_records = [record.distractor_only for record in records if record.distractor_only is not None]

    metrics: dict[str, float] = {
        "utility_examples": float(len(records)),
        "utility_evidence_only_examples": float(len(evidence_only_records)),
        "utility_evidence_dropped_examples": float(len(dropped_records)),
        "utility_distractor_examples": float(len(distractor_records)),
    }

    if evidence_only_records:
        metrics.update(
            {
                "evidence_sufficiency_relation": _accuracy(evidence_only_records, _relation_ok),
                "evidence_sufficiency_novelty": _novelty_accuracy(evidence_only_records),
                "evidence_sufficiency_full": _accuracy(
                    [record for record in evidence_only_records if _novelty_present(record)],
                    _full_ok,
                ),
            }
        )

    if dropped_records:
        base_relation_accuracy = _accuracy(base_records, _relation_ok)
        dropped_relation_accuracy = _accuracy(dropped_records, _relation_ok)
        base_full_records = [record for record in base_records if _novelty_present(record)]
        dropped_full_records = [record for record in dropped_records if _novelty_present(record)]
        base_full_accuracy = _accuracy(base_full_records, _full_ok)
        dropped_full_accuracy = _accuracy(dropped_full_records, _full_ok)
        relation_flip_denominator = 0
        relation_flip_count = 0
        full_flip_denominator = 0
        full_flip_count = 0
        for utility_record in records:
            if utility_record.evidence_dropped is None:
                continue
            if _relation_ok(utility_record.base):
                relation_flip_denominator += 1
                relation_flip_count += int(not _relation_ok(utility_record.evidence_dropped))
            if _novelty_present(utility_record.base) and _full_ok(utility_record.base):
                full_flip_denominator += 1
                full_flip_count += int(not _full_ok(utility_record.evidence_dropped))
        metrics.update(
            {
                "evidence_necessity_relation_drop": base_relation_accuracy - dropped_relation_accuracy,
                "evidence_necessity_full_drop": base_full_accuracy - dropped_full_accuracy,
                "evidence_necessity_relation_flip_rate": (
                    relation_flip_count / relation_flip_denominator if relation_flip_denominator else 0.0
                ),
                "evidence_necessity_full_flip_rate": (
                    full_flip_count / full_flip_denominator if full_flip_denominator else 0.0
                ),
            }
        )

    if distractor_records:
        distractor_relation_accuracy = _accuracy(distractor_records, _relation_ok)
        distractor_full_records = [record for record in distractor_records if _novelty_present(record)]
        distractor_full_accuracy = _accuracy(distractor_full_records, _full_ok)
        relation_rejection_denominator = 0
        relation_rejection_count = 0
        full_rejection_denominator = 0
        full_rejection_count = 0
        for utility_record in records:
            if utility_record.distractor_only is None:
                continue
            if _relation_ok(utility_record.base):
                relation_rejection_denominator += 1
                relation_rejection_count += int(not _relation_ok(utility_record.distractor_only))
            if _novelty_present(utility_record.base) and _full_ok(utility_record.base):
                full_rejection_denominator += 1
                full_rejection_count += int(not _full_ok(utility_record.distractor_only))
        metrics.update(
            {
                "distractor_relation_accuracy": distractor_relation_accuracy,
                "distractor_full_accuracy": distractor_full_accuracy,
                "distractor_relation_rejection_rate": (
                    relation_rejection_count / relation_rejection_denominator
                    if relation_rejection_denominator
                    else 0.0
                ),
                "distractor_full_rejection_rate": (
                    full_rejection_count / full_rejection_denominator if full_rejection_denominator else 0.0
                ),
            }
        )

    if evidence_only_records and distractor_records:
        metrics.update(
            {
                "evidence_utility_gain_relation": metrics["evidence_sufficiency_relation"]
                - metrics["distractor_relation_accuracy"],
                "evidence_utility_gain_full": metrics["evidence_sufficiency_full"]
                - metrics["distractor_full_accuracy"],
            }
        )

    return metrics
