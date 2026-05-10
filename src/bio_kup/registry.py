from __future__ import annotations

from pathlib import Path

from bio_kup.config import ExperimentConfig
from bio_kup.datasets import BioREDAdapter, CDRAdapter, ChemProtAdapter, DDI2013Adapter, GDAAdapter
from bio_kup.models import EncoderBaselineModel, EvidenceFirstModel, LLMBaselineModel, PipelineBaselineModel


def build_dataset(name: str, root: str | Path):
    adapters = {
        "biored": BioREDAdapter,
        "cdr": CDRAdapter,
        "ddi2013": DDI2013Adapter,
        "gda": GDAAdapter,
        "chemprot": ChemProtAdapter,
    }
    if name not in adapters:
        raise ValueError(f"Unsupported dataset: {name}")
    return adapters[name](root=root)


def build_model(config: ExperimentConfig):
    relation_labels = config.relation_labels
    novelty_labels = config.novelty_labels
    if config.model_type == "encoder_baseline":
        return EncoderBaselineModel(
            encoder_name=config.encoder_name,
            relation_labels=relation_labels,
            novelty_labels=novelty_labels,
        )
    if config.model_type == "pipeline_baseline":
        return PipelineBaselineModel(
            encoder_name=config.encoder_name,
            relation_labels=relation_labels,
            novelty_labels=novelty_labels,
        )
    if config.model_type == "evidence_first":
        return EvidenceFirstModel(
            encoder_name=config.encoder_name,
            relation_labels=relation_labels,
            novelty_labels=novelty_labels,
            use_knowledge=config.knowledge_enabled,
            use_evidence_summary=config.use_evidence_summary,
            use_pair_embedding=config.use_pair_embedding,
            max_evidence_sentences=config.max_evidence_sentences,
        )
    if config.model_type == "llm_baseline":
        return LLMBaselineModel(
            model_name=str(config.raw["llm_baselines"]["model_name"]),
            mode="zero_shot",
            relation_labels=relation_labels,
            novelty_labels=novelty_labels,
        )
    raise ValueError(f"Unsupported model type: {config.model_type}")
