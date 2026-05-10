from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    raw: dict[str, Any]
    source_path: Path | None = None

    def _section(self, key: str) -> dict[str, Any]:
        return dict(self.raw.get(key, {}))

    @property
    def workspace_dir(self) -> Path:
        if self.source_path is None:
            return Path.cwd()
        config_parent = self.source_path.parent
        if config_parent.name == "configs":
            return config_parent.parent
        return config_parent

    @property
    def experiment_name(self) -> str:
        return str(self.raw["experiment"]["name"])

    @property
    def output_dir(self) -> Path:
        raw_path = Path(self.raw["experiment"]["output_dir"])
        if raw_path.is_absolute():
            return raw_path
        return self.workspace_dir / raw_path

    @property
    def primary_dataset(self) -> str:
        return str(self.raw["task"]["primary_dataset"])

    @property
    def auxiliary_datasets(self) -> list[str]:
        return list(self.raw["task"].get("auxiliary_datasets", []))

    @property
    def model_type(self) -> str:
        return str(self.raw["model"]["type"])

    @property
    def encoder_name(self) -> str:
        return str(self.raw["model"]["encoder_name"])

    @property
    def hidden_size(self) -> int:
        return int(self.raw["model"]["hidden_size"])

    @property
    def use_evidence_summary(self) -> bool:
        return bool(self.raw["model"].get("use_evidence_summary", True))

    @property
    def use_pair_embedding(self) -> bool:
        return bool(self.raw["model"].get("use_pair_embedding", True))

    @property
    def knowledge_enabled(self) -> bool:
        return bool(self.raw["knowledge"].get("enabled", False))

    @property
    def local_files_only(self) -> bool:
        return bool(self.raw["model"].get("local_files_only", False))

    @property
    def allow_simple_fallback(self) -> bool:
        return bool(self.raw["model"].get("allow_simple_fallback", True))

    @property
    def relation_labels(self) -> list[str]:
        return list(self.raw["model"]["relation_labels"])

    @property
    def novelty_labels(self) -> list[str]:
        return list(self.raw["model"]["novelty_labels"])

    @property
    def max_evidence_sentences(self) -> int:
        return int(self.raw["knowledge"]["max_evidence_sentences"])

    @property
    def llm_enabled(self) -> bool:
        return bool(self.raw["llm_baselines"]["enabled"])

    @property
    def batch_size(self) -> int:
        return int(self.raw["training"]["batch_size"])

    @property
    def learning_rate(self) -> float:
        return float(self.raw["training"]["learning_rate"])

    @property
    def num_epochs(self) -> int:
        return int(self.raw["training"]["num_epochs"])

    @property
    def weight_decay(self) -> float:
        return float(self.raw["training"].get("weight_decay", 0.0))

    @property
    def warmup_ratio(self) -> float:
        return float(self.raw["training"].get("warmup_ratio", 0.0))

    @property
    def gradient_accumulation_steps(self) -> int:
        return int(self.raw["training"].get("gradient_accumulation_steps", 1))

    @property
    def early_stopping_patience(self) -> int:
        return int(self.raw["training"].get("early_stopping_patience", 2))

    @property
    def monitor_metric(self) -> str:
        return str(self.raw["training"].get("monitor_metric", "joint_relation_evidence"))

    @property
    def monitor_mode(self) -> str:
        return str(self.raw["training"].get("monitor_mode", "max"))

    @property
    def relation_loss_weighting(self) -> str:
        return str(self.raw["training"].get("relation_loss_weighting", "none"))

    @property
    def relation_loss_weight(self) -> float:
        return float(self.raw["training"].get("relation_loss_weight", 1.0))

    @property
    def evidence_loss_weight(self) -> float:
        return float(self.raw["training"].get("evidence_loss_weight", 1.0))

    @property
    def novelty_loss_weight(self) -> float:
        return float(self.raw["training"].get("novelty_loss_weight", 1.0))

    @property
    def relation_group_loss_weight(self) -> float:
        return float(self.raw["training"].get("relation_group_loss_weight", 0.0))

    @property
    def use_relation_group_head(self) -> bool:
        return bool(self.raw["training"].get("use_relation_group_head", False))

    @property
    def max_document_tokens(self) -> int:
        return int(self.raw["model"].get("max_document_tokens", 512))

    @property
    def max_sentence_length(self) -> int:
        return int(self.raw["model"].get("max_tokens_per_sentence", 96))

    @property
    def max_sentences(self) -> int:
        return int(self.raw["model"].get("max_sentences", 32))

    @property
    def evidence_threshold(self) -> float:
        return float(self.raw["knowledge"].get("evidence_threshold", 0.5))

    @property
    def export_predictions(self) -> bool:
        return bool(self.raw["evaluation"].get("export_predictions", True))

    @property
    def utility_evaluation_enabled(self) -> bool:
        return bool(self.raw["evaluation"].get("utility_evaluation_enabled", False))

    @property
    def utility_top_k(self) -> int:
        return int(self.raw["model"].get("utility_top_k", self.max_evidence_sentences))

    @property
    def utility_reranker_hidden_size(self) -> int:
        return int(self.raw["model"].get("utility_reranker_hidden_size", self.hidden_size))

    @property
    def utility_reranker_enabled(self) -> bool:
        return bool(self.raw["model"].get("utility_reranker_enabled", True))

    @property
    def evidence_summary_top_k(self) -> int:
        return int(self.raw["model"].get("evidence_summary_top_k", 0))

    @property
    def evidence_interaction_enabled(self) -> bool:
        return bool(self.raw["model"].get("evidence_interaction_enabled", False))

    @property
    def evidence_interaction_top_k(self) -> int:
        return int(self.raw["model"].get("evidence_interaction_top_k", self.max_evidence_sentences))

    @property
    def evidence_interaction_heads(self) -> int:
        return int(self.raw["model"].get("evidence_interaction_heads", 4))

    @property
    def evidence_interaction_min_active_sentences(self) -> int:
        return int(self.raw["model"].get("evidence_interaction_min_active_sentences", 1))

    @property
    def evidence_interaction_active_weight_threshold(self) -> float:
        return float(self.raw["model"].get("evidence_interaction_active_weight_threshold", 0.0))

    @property
    def evidence_graph_enabled(self) -> bool:
        return bool(self.raw["model"].get("evidence_graph_enabled", False))

    @property
    def utility_counterfactual_enabled(self) -> bool:
        return bool(self.raw["training"].get("utility_counterfactual_enabled", False))

    @property
    def utility_sufficiency_loss_weight(self) -> float:
        return float(self.raw["training"].get("utility_sufficiency_loss_weight", 0.0))

    @property
    def utility_necessity_loss_weight(self) -> float:
        return float(self.raw["training"].get("utility_necessity_loss_weight", 0.0))

    @property
    def utility_distractor_loss_weight(self) -> float:
        return float(self.raw["training"].get("utility_distractor_loss_weight", 0.0))

    @property
    def utility_margin(self) -> float:
        return float(self.raw["training"].get("utility_margin", 0.2))

    @property
    def multi_evidence_loss_weight(self) -> float:
        return float(self.raw["training"].get("multi_evidence_loss_weight", 1.0))

    @property
    def max_prior_snippets(self) -> int:
        return int(self.raw["model"].get("max_prior_snippets", 3))

    @property
    def max_prior_tokens(self) -> int:
        return int(self.raw["model"].get("max_prior_tokens", 96))

    @property
    def prior_attention_heads(self) -> int:
        return int(self.raw["model"].get("prior_attention_heads", 4))

    @property
    def random_prior_control(self) -> bool:
        return bool(self.raw["model"].get("random_prior_control", False))

    @property
    def consistency_loss_weight(self) -> float:
        return float(self.raw["training"].get("consistency_loss_weight", 0.0))


def load_config(path: str | Path) -> ExperimentConfig:
    source_path = Path(path).resolve()
    with source_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ExperimentConfig(raw=raw, source_path=source_path)
