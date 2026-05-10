from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from bio_kup.config import ExperimentConfig
from bio_kup.data import (
    BaselineCollator,
    EvidenceFirstCollator,
    LabelVocab,
    PairDataset,
    PriorEvidenceCollator,
    flatten_documents,
    move_batch_to_device,
)
from bio_kup.datasets import BaseDatasetAdapter
from bio_kup.metrics import (
    PredictionRecord,
    UtilityPredictionRecord,
    consistency_metrics,
    evidence_metrics,
    joint_metrics,
    novelty_metrics,
    relation_metrics,
    utility_metrics,
)
from bio_kup.models.torch_models import (
    EncoderBaselineModule,
    EvidenceFirstModule,
    PipelineBaselineModule,
    PriorConcatEvidenceModule,
    PriorGuidedConflictLiteModule,
    UtilityAwareEvidenceModule,
)
from bio_kup.schemas import CandidatePair, ModelOutput, PairExample
from bio_kup.simple_text import SimpleTokenizer
from bio_kup.utils import set_seed


@dataclass
class DatasetBundle:
    tokenizer: Any
    train_loader: DataLoader
    dev_loader: DataLoader
    train_pairs: list[PairExample]
    dev_pairs: list[PairExample]


def create_label_vocab(config: ExperimentConfig) -> LabelVocab:
    return LabelVocab.from_config(config.relation_labels, config.novelty_labels)


def build_loaders(
    config: ExperimentConfig,
    dataset: BaseDatasetAdapter,
    label_vocab: LabelVocab,
    eval_split: str = "dev",
) -> DatasetBundle:
    tokenizer = load_tokenizer(config)
    train_pairs = flatten_documents(dataset.load_split("train"))
    dev_pairs = flatten_documents(dataset.load_split(eval_split))
    train_dataset = PairDataset(train_pairs)
    dev_dataset = PairDataset(dev_pairs)

    if config.model_type == "encoder_baseline":
        collator = BaselineCollator(
            tokenizer=tokenizer,
            label_vocab=label_vocab,
            max_length=config.max_document_tokens,
        )
    elif config.model_type in {"prior_concat_evidence", "prior_guided_conflict_lite"}:
        collator = PriorEvidenceCollator(
            tokenizer=tokenizer,
            label_vocab=label_vocab,
            max_sentence_length=config.max_sentence_length,
            max_sentences=config.max_sentences,
            max_prior_tokens=config.max_prior_tokens,
            max_prior_snippets=config.max_prior_snippets,
            random_prior_control=config.random_prior_control,
        )
    else:
        collator = EvidenceFirstCollator(
            tokenizer=tokenizer,
            label_vocab=label_vocab,
            max_sentence_length=config.max_sentence_length,
            max_sentences=config.max_sentences,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    return DatasetBundle(
        tokenizer=tokenizer,
        train_loader=train_loader,
        dev_loader=dev_loader,
        train_pairs=train_pairs,
        dev_pairs=dev_pairs,
    )


def load_tokenizer(config: ExperimentConfig):
    if config.encoder_name == "local-hash-encoder":
        return SimpleTokenizer()
    try:
        return AutoTokenizer.from_pretrained(
            config.encoder_name,
            local_files_only=config.local_files_only,
        )
    except OSError:
        if not config.allow_simple_fallback:
            raise
        return SimpleTokenizer()


def compute_class_weights(labels: list[str], label_order: list[str], mode: str) -> torch.Tensor | None:
    if mode != "balanced" or not labels:
        return None
    counts = {label: 0 for label in label_order}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    num_classes = len(label_order)
    total = sum(counts.values())
    weights = []
    for label in label_order:
        count = max(counts.get(label, 0), 1)
        weights.append(total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float)


def build_trainable_model(
    config: ExperimentConfig,
    label_vocab: LabelVocab,
    tokenizer,
    train_pairs: list[PairExample],
) -> torch.nn.Module:
    relation_count = len(label_vocab.relation_to_id)
    novelty_count = len(label_vocab.novelty_to_id)
    relation_group_count = len(label_vocab.relation_group_to_id) if config.use_relation_group_head else 0
    relation_weights = compute_class_weights(
        labels=[pair.relation_label for pair in train_pairs],
        label_order=config.relation_labels,
        mode=config.relation_loss_weighting,
    )
    novelty_labels = [pair.novelty_label for pair in train_pairs if pair.novelty_label is not None]
    novelty_weights = compute_class_weights(
        labels=novelty_labels,
        label_order=config.novelty_labels,
        mode=config.relation_loss_weighting,
    )

    common_kwargs = {
        "encoder_name": config.encoder_name,
        "relation_count": relation_count,
        "novelty_count": novelty_count,
        "relation_group_count": relation_group_count,
        "hidden_size": config.hidden_size,
        "tokenizer": tokenizer,
        "relation_class_weights": relation_weights,
        "novelty_class_weights": novelty_weights,
        "relation_loss_weight": config.relation_loss_weight,
        "novelty_loss_weight": config.novelty_loss_weight,
        "relation_group_loss_weight": config.relation_group_loss_weight,
        "local_files_only": config.local_files_only,
        "allow_simple_fallback": config.allow_simple_fallback,
    }
    if config.model_type == "encoder_baseline":
        return EncoderBaselineModule(**common_kwargs)
    if config.model_type == "pipeline_baseline":
        return PipelineBaselineModule(
            **common_kwargs,
            evidence_loss_weight=config.evidence_loss_weight,
        )
    if config.model_type == "evidence_first":
        return EvidenceFirstModule(
            **common_kwargs,
            max_evidence_sentences=config.max_evidence_sentences,
            use_knowledge=config.knowledge_enabled,
            use_evidence_summary=config.use_evidence_summary,
            use_pair_embedding=config.use_pair_embedding,
            evidence_loss_weight=config.evidence_loss_weight,
            multi_evidence_loss_weight=config.multi_evidence_loss_weight,
        )
    if config.model_type == "utility_aware_evidence":
        return UtilityAwareEvidenceModule(
            **common_kwargs,
            max_evidence_sentences=config.max_evidence_sentences,
            utility_top_k=config.utility_top_k,
            utility_reranker_hidden_size=config.utility_reranker_hidden_size,
            utility_reranker_enabled=config.utility_reranker_enabled,
            evidence_summary_top_k=config.evidence_summary_top_k,
            evidence_interaction_enabled=config.evidence_interaction_enabled,
            evidence_interaction_top_k=config.evidence_interaction_top_k,
            evidence_interaction_heads=config.evidence_interaction_heads,
            evidence_interaction_min_active_sentences=config.evidence_interaction_min_active_sentences,
            evidence_interaction_active_weight_threshold=config.evidence_interaction_active_weight_threshold,
            evidence_graph_enabled=config.evidence_graph_enabled,
            use_knowledge=config.knowledge_enabled,
            use_evidence_summary=config.use_evidence_summary,
            use_pair_embedding=config.use_pair_embedding,
            evidence_loss_weight=config.evidence_loss_weight,
            utility_counterfactual_enabled=config.utility_counterfactual_enabled,
            utility_sufficiency_loss_weight=config.utility_sufficiency_loss_weight,
            utility_necessity_loss_weight=config.utility_necessity_loss_weight,
            utility_distractor_loss_weight=config.utility_distractor_loss_weight,
            utility_margin=config.utility_margin,
            multi_evidence_loss_weight=config.multi_evidence_loss_weight,
        )
    if config.model_type == "prior_concat_evidence":
        return PriorConcatEvidenceModule(
            **common_kwargs,
            max_evidence_sentences=config.max_evidence_sentences,
            utility_top_k=config.utility_top_k,
            utility_reranker_hidden_size=config.utility_reranker_hidden_size,
            evidence_summary_top_k=config.evidence_summary_top_k,
            use_knowledge=config.knowledge_enabled,
            use_evidence_summary=config.use_evidence_summary,
            use_pair_embedding=config.use_pair_embedding,
            evidence_loss_weight=config.evidence_loss_weight,
            consistency_loss_weight=config.consistency_loss_weight,
            multi_evidence_loss_weight=config.multi_evidence_loss_weight,
        )
    if config.model_type == "prior_guided_conflict_lite":
        return PriorGuidedConflictLiteModule(
            **common_kwargs,
            max_evidence_sentences=config.max_evidence_sentences,
            utility_top_k=config.utility_top_k,
            utility_reranker_hidden_size=config.utility_reranker_hidden_size,
            prior_attention_heads=config.prior_attention_heads,
            evidence_summary_top_k=config.evidence_summary_top_k,
            use_knowledge=config.knowledge_enabled,
            use_evidence_summary=config.use_evidence_summary,
            use_pair_embedding=config.use_pair_embedding,
            evidence_loss_weight=config.evidence_loss_weight,
            consistency_loss_weight=config.consistency_loss_weight,
            multi_evidence_loss_weight=config.multi_evidence_loss_weight,
        )
    raise ValueError(f"Unsupported trainable model type: {config.model_type}")


def select_predicted_evidence(
    pair: PairExample,
    evidence_logits: torch.Tensor | None,
    row_index: int,
    max_evidence_sentences: int,
    evidence_threshold: float,
) -> tuple[list[int], dict[int, float]]:
    if evidence_logits is None:
        return [], {}
    row = evidence_logits[row_index]
    valid_count = min(len(pair.sentences), row.shape[0])
    if valid_count == 0:
        return [], {}

    probabilities = torch.sigmoid(row[:valid_count])
    score_map = {idx: float(probabilities[idx].item()) for idx in range(valid_count)}
    ranked_indices = torch.argsort(probabilities, descending=True)[:max_evidence_sentences].tolist()
    selected = [int(index) for index in ranked_indices if float(probabilities[index].item()) >= evidence_threshold]
    if not selected and ranked_indices:
        selected = [int(ranked_indices[0])]
    return sorted(selected), score_map


def batch_to_prediction_records(
    batch: dict[str, Any],
    forward_output,
    relation_labels: list[str],
    novelty_labels: list[str],
    max_evidence_sentences: int,
    evidence_threshold: float,
) -> list[PredictionRecord]:
    relation_probs = torch.softmax(forward_output.relation_logits, dim=-1).detach().cpu()
    relation_predictions = torch.argmax(relation_probs, dim=-1).tolist()
    novelty_probs = None
    novelty_predictions = None
    if forward_output.novelty_logits is not None:
        novelty_probs = torch.softmax(forward_output.novelty_logits, dim=-1).detach().cpu()
        novelty_predictions = torch.argmax(novelty_probs, dim=-1).tolist()
    consistency_probs = None
    consistency_predictions = None
    consistency_label_names = ["consistent", "conflicting"]
    if getattr(forward_output, "consistency_logits", None) is not None:
        consistency_probs = torch.softmax(forward_output.consistency_logits, dim=-1).detach().cpu()
        consistency_predictions = torch.argmax(consistency_probs, dim=-1).tolist()

    records: list[PredictionRecord] = []
    pair_examples: list[PairExample] = batch["pair_examples"]
    evidence_logits = forward_output.evidence_logits.detach().cpu() if forward_output.evidence_logits is not None else None
    for idx, pair in enumerate(pair_examples):
        pred_relation = relation_labels[relation_predictions[idx]]
        pred_novelty = None
        novelty_score_map: dict[str, float] = {}
        if novelty_predictions is not None and novelty_probs is not None:
            pred_novelty = novelty_labels[novelty_predictions[idx]]
            novelty_score_map = {
                label: float(novelty_probs[idx][label_index].item())
                for label_index, label in enumerate(novelty_labels)
            }
        pred_evidence, evidence_score_map = select_predicted_evidence(
            pair=pair,
            evidence_logits=evidence_logits,
            row_index=idx,
            max_evidence_sentences=max_evidence_sentences,
            evidence_threshold=evidence_threshold,
        )
        relation_score_map = {
            label: float(relation_probs[idx][label_index].item())
            for label_index, label in enumerate(relation_labels)
        }
        pred_consistency = None
        consistency_score_map: dict[str, float] = {}
        if consistency_predictions is not None and consistency_probs is not None:
            pred_consistency = consistency_label_names[consistency_predictions[idx]]
            consistency_score_map = {
                label: float(consistency_probs[idx][label_index].item())
                for label_index, label in enumerate(consistency_label_names)
            }
        records.append(
            PredictionRecord(
                gold=CandidatePair(
                    head_id=pair.head_id,
                    tail_id=pair.tail_id,
                    relation_label=pair.relation_label,
                    evidence_sentence_ids=pair.evidence_sentence_ids,
                    novelty_label=pair.novelty_label,
                ),
                pred=ModelOutput(
                    relation_label=pred_relation,
                    evidence_sentence_ids=pred_evidence,
                    novelty_label=pred_novelty,
                    relation_scores=relation_score_map,
                    evidence_scores=evidence_score_map,
                    novelty_scores=novelty_score_map,
                    consistency_label=pred_consistency,
                    consistency_scores=consistency_score_map,
                ),
                document_id=pair.document_id,
                pair_id=pair.pair_id,
                dataset_name=pair.dataset_name,
                head_text=pair.head_text,
                tail_text=pair.tail_text,
                head_type=pair.head_type,
                tail_type=pair.tail_type,
                gold_consistency=pair.consistency_label,
                pred_consistency=pred_consistency,
                consistency_scores=consistency_score_map,
                prior_snippets=[
                    {
                        "prior_pmid": snippet.prior_pmid,
                        "prior_year": snippet.prior_year,
                        "prior_title": snippet.prior_title,
                        "prior_text": snippet.prior_text,
                        "source_type": snippet.source_type,
                        "retrieval_score": snippet.retrieval_score,
                    }
                    for snippet in pair.prior_snippets
                ],
            )
        )
    return records


def clone_prediction_record_with_evidence(
    record: PredictionRecord,
    evidence_sentence_ids: list[int],
    evidence_scores: dict[int, float],
) -> PredictionRecord:
    return PredictionRecord(
        gold=record.gold,
        pred=ModelOutput(
            relation_label=record.pred.relation_label,
            evidence_sentence_ids=list(evidence_sentence_ids),
            novelty_label=record.pred.novelty_label,
            relation_scores=dict(record.pred.relation_scores),
            evidence_scores=dict(evidence_scores),
            novelty_scores=dict(record.pred.novelty_scores),
            consistency_label=record.pred.consistency_label,
            consistency_scores=dict(record.pred.consistency_scores),
        ),
        document_id=record.document_id,
        pair_id=record.pair_id,
        dataset_name=record.dataset_name,
        head_text=record.head_text,
        tail_text=record.tail_text,
        head_type=record.head_type,
        tail_type=record.tail_type,
        gold_consistency=record.gold_consistency,
        pred_consistency=record.pred_consistency,
        consistency_scores=record.consistency_scores,
        prior_snippets=record.prior_snippets,
    )


def build_selected_evidence_mask(
    pair_examples: list[PairExample],
    base_records: list[PredictionRecord],
    valid_sentence_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[bool]]:
    mask = torch.zeros_like(valid_sentence_mask, dtype=torch.float)
    applicability: list[bool] = []
    for row_index, (pair, record) in enumerate(zip(pair_examples, base_records, strict=False)):
        valid_count = min(len(pair.sentences), valid_sentence_mask.shape[1])
        selected = [idx for idx in record.pred.evidence_sentence_ids if 0 <= idx < valid_count]
        applicability.append(bool(selected))
        for sentence_index in selected:
            mask[row_index, sentence_index] = 1.0
    return mask, applicability


def build_dropped_evidence_mask(
    pair_examples: list[PairExample],
    base_records: list[PredictionRecord],
    valid_sentence_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[bool]]:
    mask = torch.zeros_like(valid_sentence_mask, dtype=torch.float)
    applicability: list[bool] = []
    for row_index, (pair, record) in enumerate(zip(pair_examples, base_records, strict=False)):
        valid_count = min(len(pair.sentences), valid_sentence_mask.shape[1])
        selected = set(idx for idx in record.pred.evidence_sentence_ids if 0 <= idx < valid_count)
        remaining = [idx for idx in range(valid_count) if idx not in selected]
        applicability.append(bool(remaining))
        for sentence_index in remaining:
            mask[row_index, sentence_index] = 1.0
    return mask, applicability


def build_distractor_evidence_mask(
    pair_examples: list[PairExample],
    base_records: list[PredictionRecord],
    valid_sentence_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[bool]]:
    mask = torch.zeros_like(valid_sentence_mask, dtype=torch.float)
    applicability: list[bool] = []
    for row_index, (pair, record) in enumerate(zip(pair_examples, base_records, strict=False)):
        valid_count = min(len(pair.sentences), valid_sentence_mask.shape[1])
        selected = set(idx for idx in record.pred.evidence_sentence_ids if 0 <= idx < valid_count)
        selected_count = max(1, len(selected))
        candidates = [idx for idx in range(valid_count) if idx not in selected]
        ranked_candidates = sorted(
            candidates,
            key=lambda idx: record.pred.evidence_scores.get(idx, 0.0),
            reverse=True,
        )
        distractors = ranked_candidates[:selected_count]
        applicability.append(bool(distractors))
        for sentence_index in distractors:
            mask[row_index, sentence_index] = 1.0
    return mask, applicability


def build_utility_view_records(
    model: torch.nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    config: ExperimentConfig,
    base_records: list[PredictionRecord],
) -> list[UtilityPredictionRecord]:
    pair_examples: list[PairExample] = batch["pair_examples"]
    utility_records = [UtilityPredictionRecord(base=record) for record in base_records]
    if not hasattr(model, "forward") or "valid_sentence_mask" not in batch:
        return utility_records

    model_batch = move_batch_to_device(batch, device)
    view_builders = (
        ("evidence_only", build_selected_evidence_mask),
        ("evidence_dropped", build_dropped_evidence_mask),
        ("distractor_only", build_distractor_evidence_mask),
    )

    for view_name, builder in view_builders:
        override_mask, applicability = builder(
            pair_examples=pair_examples,
            base_records=base_records,
            valid_sentence_mask=model_batch["valid_sentence_mask"],
        )
        outputs = model(**model_batch, evidence_mask_override=override_mask)
        view_records = batch_to_prediction_records(
            batch={**model_batch, "pair_examples": pair_examples},
            forward_output=outputs,
            relation_labels=config.relation_labels,
            novelty_labels=config.novelty_labels,
            max_evidence_sentences=config.max_evidence_sentences,
            evidence_threshold=config.evidence_threshold,
        )
        for row_index, applicable in enumerate(applicability):
            if not applicable:
                continue
            base_record = base_records[row_index]
            patched_record = clone_prediction_record_with_evidence(
                record=view_records[row_index],
                evidence_sentence_ids=base_record.pred.evidence_sentence_ids,
                evidence_scores=base_record.pred.evidence_scores,
            )
            setattr(utility_records[row_index], view_name, patched_record)
    return utility_records


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    config: ExperimentConfig,
) -> tuple[dict[str, float], list[PredictionRecord]]:
    metrics, records, _ = evaluate_model_with_utility_records(model, dataloader, device, config)
    return metrics, records


def evaluate_model_with_utility_records(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    config: ExperimentConfig,
) -> tuple[dict[str, float], list[PredictionRecord], list[UtilityPredictionRecord]]:
    model.eval()
    records: list[PredictionRecord] = []
    utility_records: list[UtilityPredictionRecord] = []
    with torch.no_grad():
        for batch in dataloader:
            pair_examples = batch["pair_examples"]
            model_batch = move_batch_to_device(batch, device)
            outputs = model(**model_batch)
            model_batch["pair_examples"] = pair_examples
            records.extend(
                batch_to_prediction_records(
                    batch=model_batch,
                    forward_output=outputs,
                    relation_labels=config.relation_labels,
                    novelty_labels=config.novelty_labels,
                    max_evidence_sentences=config.max_evidence_sentences,
                    evidence_threshold=config.evidence_threshold,
                )
            )
            if config.model_type in {"evidence_first", "utility_aware_evidence"} and config.utility_evaluation_enabled:
                utility_records.extend(
                    build_utility_view_records(
                        model=model,
                        batch=batch,
                        device=device,
                        config=config,
                        base_records=records[-len(pair_examples) :],
                    )
                )
    metrics = {}
    metrics.update(relation_metrics(records))
    metrics.update(evidence_metrics(records))
    metrics.update(novelty_metrics(records))
    metrics.update(joint_metrics(records))
    metrics.update(consistency_metrics(records))
    metrics.update(utility_metrics(utility_records))
    return metrics, records, utility_records


def compute_monitor_score(metrics: dict[str, float], config: ExperimentConfig) -> float:
    if config.monitor_metric == "composite":
        return metrics.get("joint_relation_evidence", 0.0) + metrics.get("novelty_macro_f1", 0.0)
    return metrics.get(config.monitor_metric, 0.0)


def is_improvement(current: float, best: float, mode: str) -> bool:
    if mode == "min":
        return current < best
    return current > best


def serialize_prediction_record(record: PredictionRecord) -> dict[str, Any]:
    return {
        "document_id": record.document_id,
        "pair_id": record.pair_id,
        "dataset_name": record.dataset_name,
        "head_text": record.head_text,
        "tail_text": record.tail_text,
        "head_type": record.head_type,
        "tail_type": record.tail_type,
        "head_id": record.gold.head_id,
        "tail_id": record.gold.tail_id,
        "gold_relation": record.gold.relation_label,
        "pred_relation": record.pred.relation_label,
        "gold_evidence_sentence_ids": record.gold.evidence_sentence_ids,
        "pred_evidence_sentence_ids": record.pred.evidence_sentence_ids,
        "gold_novelty": record.gold.novelty_label,
        "pred_novelty": record.pred.novelty_label,
        "relation_scores": record.pred.relation_scores,
        "evidence_scores": record.pred.evidence_scores,
        "novelty_scores": record.pred.novelty_scores,
        "gold_consistency": record.gold_consistency,
        "pred_consistency": record.pred_consistency,
        "consistency_scores": record.consistency_scores or record.pred.consistency_scores,
        "prior_snippets": record.prior_snippets or [],
    }


def write_prediction_dump(path: Path, records: list[PredictionRecord]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(serialize_prediction_record(record), ensure_ascii=False) + "\n")


def serialize_utility_prediction_record(record: UtilityPredictionRecord) -> dict[str, Any]:
    return {
        "base": serialize_prediction_record(record.base),
        "evidence_only": (
            serialize_prediction_record(record.evidence_only) if record.evidence_only is not None else None
        ),
        "evidence_dropped": (
            serialize_prediction_record(record.evidence_dropped) if record.evidence_dropped is not None else None
        ),
        "distractor_only": (
            serialize_prediction_record(record.distractor_only) if record.distractor_only is not None else None
        ),
    }


def write_utility_prediction_dump(path: Path, records: list[UtilityPredictionRecord]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(serialize_utility_prediction_record(record), ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def train(
    config: ExperimentConfig,
    dataset: BaseDatasetAdapter,
    output_dir: Path,
    eval_split: str = "dev",
    final_eval_split: str | None = None,
) -> dict[str, float]:
    set_seed(int(config.raw["experiment"]["seed"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "resolved_config.json", config.raw)
    label_vocab = create_label_vocab(config)
    bundle = build_loaders(config, dataset, label_vocab, eval_split=eval_split)
    model = build_trainable_model(config, label_vocab, bundle.tokenizer, bundle.train_pairs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    gradient_accumulation_steps = max(1, config.gradient_accumulation_steps)
    total_optimization_steps = max(1, (len(bundle.train_loader) * config.num_epochs) // gradient_accumulation_steps)
    warmup_steps = int(total_optimization_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimization_steps,
    )

    best_metrics: dict[str, float] = {}
    best_score = float("inf") if config.monitor_mode == "min" else float("-inf")
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(config.num_epochs):
        model.train()
        optimizer.zero_grad()
        progress = tqdm(
            bundle.train_loader,
            desc=f"epoch {epoch + 1}",
            leave=False,
            disable=not sys.stderr.isatty(),
        )
        running_loss = 0.0

        for step, batch in enumerate(progress, start=1):
            model_batch = move_batch_to_device(batch, device)
            outputs = model(**model_batch)
            loss = outputs.loss
            if loss is None:
                raise RuntimeError("Model returned no loss during training.")
            raw_loss = float(loss.item())
            running_loss += raw_loss
            loss = loss / gradient_accumulation_steps
            loss.backward()

            should_step = step % gradient_accumulation_steps == 0 or step == len(bundle.train_loader)
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            progress.set_postfix(loss=f"{raw_loss:.4f}")

        metrics, records = evaluate_model(model, bundle.dev_loader, device, config)
        monitor_score = compute_monitor_score(metrics, config)
        epoch_summary = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(len(bundle.train_loader), 1),
            "monitor_metric": config.monitor_metric,
            "monitor_score": monitor_score,
            "metrics": metrics,
        }
        history.append(epoch_summary)

        if is_improvement(monitor_score, best_score, config.monitor_mode):
            best_score = monitor_score
            best_metrics = metrics
            epochs_without_improvement = 0
            torch.save(model.state_dict(), output_dir / "best_model.pt")
            write_json(output_dir / "best_metrics.json", best_metrics)
            if config.export_predictions:
                write_prediction_dump(output_dir / "dev_predictions.jsonl", records)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.early_stopping_patience:
                break

    bundle.tokenizer.save_pretrained(output_dir / "tokenizer")
    write_json(output_dir / "training_history.json", history)
    if not best_metrics:
        best_metrics, records = evaluate_model(model, bundle.dev_loader, device, config)
        write_json(output_dir / "best_metrics.json", best_metrics)
        if config.export_predictions:
            write_prediction_dump(output_dir / "dev_predictions.jsonl", records)

    if final_eval_split and final_eval_split != eval_split:
        checkpoint_path = output_dir / "best_model.pt"
        if checkpoint_path.exists():
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        final_bundle = build_loaders(config, dataset, label_vocab, eval_split=final_eval_split)
        final_metrics, final_records, final_utility_records = evaluate_model_with_utility_records(
            model,
            final_bundle.dev_loader,
            device,
            config,
        )
        write_json(output_dir / f"{dataset.dataset_name}_{final_eval_split}_metrics.json", final_metrics)
        if config.export_predictions:
            write_prediction_dump(output_dir / f"{final_eval_split}_predictions.jsonl", final_records)
            if config.utility_evaluation_enabled:
                write_utility_prediction_dump(
                    output_dir / f"{final_eval_split}_utility_predictions.jsonl",
                    final_utility_records,
                )
        return final_metrics
    return best_metrics
