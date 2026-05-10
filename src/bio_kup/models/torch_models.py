from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel

from bio_kup.simple_text import SimpleEncoder, SimpleTokenizer


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    masked_hidden = last_hidden_state * mask
    summed = masked_hidden.sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.masked_fill(~mask, -1e9)
    return torch.softmax(masked_logits, dim=-1)


@dataclass
class ForwardOutput:
    loss: torch.Tensor | None
    relation_logits: torch.Tensor
    novelty_logits: torch.Tensor | None
    evidence_logits: torch.Tensor | None
    consistency_logits: torch.Tensor | None = None


class EncoderBaselineModule(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        relation_count: int,
        novelty_count: int,
        relation_group_count: int,
        hidden_size: int,
        tokenizer,
        relation_class_weights: torch.Tensor | None = None,
        novelty_class_weights: torch.Tensor | None = None,
        relation_loss_weight: float = 1.0,
        novelty_loss_weight: float = 1.0,
        relation_group_loss_weight: float = 0.0,
        local_files_only: bool = False,
        allow_simple_fallback: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = load_encoder(
            encoder_name=encoder_name,
            hidden_size=hidden_size,
            tokenizer=tokenizer,
            local_files_only=local_files_only,
            allow_simple_fallback=allow_simple_fallback,
        )
        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.relation_head = nn.Linear(hidden_size, relation_count)
        self.novelty_head = nn.Linear(hidden_size, novelty_count) if novelty_count > 0 else None
        self.relation_group_head = nn.Linear(hidden_size, relation_group_count) if relation_group_count > 0 else None
        self.register_buffer("relation_class_weights", relation_class_weights)
        self.register_buffer("novelty_class_weights", novelty_class_weights)
        self.relation_loss_weight = relation_loss_weight
        self.novelty_loss_weight = novelty_loss_weight
        self.relation_group_loss_weight = relation_group_loss_weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        relation_labels: torch.Tensor | None = None,
        relation_group_labels: torch.Tensor | None = None,
        novelty_labels: torch.Tensor | None = None,
        **_: Any,
    ) -> ForwardOutput:
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = masked_mean_pool(encoded.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled)
        relation_logits = self.relation_head(pooled)
        novelty_logits = self.novelty_head(pooled) if self.novelty_head is not None else None
        loss = None
        if relation_labels is not None:
            loss = self.relation_loss_weight * F.cross_entropy(
                relation_logits,
                relation_labels,
                weight=self.relation_class_weights,
            )
            if (
                self.relation_group_head is not None
                and relation_group_labels is not None
                and self.relation_group_loss_weight > 0.0
            ):
                relation_group_logits = self.relation_group_head(pooled)
                relation_group_loss = F.cross_entropy(relation_group_logits, relation_group_labels)
                loss = loss + (self.relation_group_loss_weight * relation_group_loss)
            if novelty_logits is not None and novelty_labels is not None and (novelty_labels != -100).any():
                valid = novelty_labels != -100
                novelty_loss = F.cross_entropy(
                    novelty_logits[valid],
                    novelty_labels[valid],
                    weight=self.novelty_class_weights,
                )
                loss = loss + (self.novelty_loss_weight * novelty_loss)
        return ForwardOutput(
            loss=loss,
            relation_logits=relation_logits,
            novelty_logits=novelty_logits,
            evidence_logits=None,
        )


class PipelineBaselineModule(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        relation_count: int,
        novelty_count: int,
        relation_group_count: int,
        hidden_size: int,
        tokenizer,
        relation_class_weights: torch.Tensor | None = None,
        novelty_class_weights: torch.Tensor | None = None,
        relation_loss_weight: float = 1.0,
        evidence_loss_weight: float = 1.0,
        novelty_loss_weight: float = 1.0,
        relation_group_loss_weight: float = 0.0,
        multi_evidence_loss_weight: float = 1.0,
        local_files_only: bool = False,
        allow_simple_fallback: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = load_encoder(
            encoder_name=encoder_name,
            hidden_size=hidden_size,
            tokenizer=tokenizer,
            local_files_only=local_files_only,
            allow_simple_fallback=allow_simple_fallback,
        )
        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.evidence_head = nn.Linear(hidden_size, 1)
        self.pair_projector = nn.Linear(hidden_size, hidden_size)
        fusion_size = hidden_size * 2
        self.relation_head = nn.Linear(fusion_size, relation_count)
        self.novelty_head = nn.Linear(fusion_size, novelty_count) if novelty_count > 0 else None
        self.relation_group_head = nn.Linear(fusion_size, relation_group_count) if relation_group_count > 0 else None
        self.register_buffer("relation_class_weights", relation_class_weights)
        self.register_buffer("novelty_class_weights", novelty_class_weights)
        self.relation_loss_weight = relation_loss_weight
        self.evidence_loss_weight = evidence_loss_weight
        self.novelty_loss_weight = novelty_loss_weight
        self.relation_group_loss_weight = relation_group_loss_weight
        self.multi_evidence_loss_weight = max(1.0, multi_evidence_loss_weight)

    def forward(
        self,
        sentence_input_ids: torch.Tensor,
        sentence_attention_mask: torch.Tensor,
        pair_input_ids: torch.Tensor,
        pair_attention_mask: torch.Tensor,
        sentence_counts: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
        relation_labels: torch.Tensor | None = None,
        relation_group_labels: torch.Tensor | None = None,
        novelty_labels: torch.Tensor | None = None,
        evidence_targets: torch.Tensor | None = None,
        **_: Any,
    ) -> ForwardOutput:
        batch_size, max_sentences = valid_sentence_mask.shape
        encoded_sentences = self.encoder(
            input_ids=sentence_input_ids,
            attention_mask=sentence_attention_mask,
        )
        flat_sentence_embeddings = masked_mean_pool(
            encoded_sentences.last_hidden_state,
            sentence_attention_mask,
        )
        sentence_embeddings = flat_sentence_embeddings.new_zeros(
            (batch_size, max_sentences, flat_sentence_embeddings.size(-1))
        )
        cursor = 0
        for batch_index, count in enumerate(sentence_counts.tolist()):
            if count == 0:
                continue
            sentence_embeddings[batch_index, :count] = flat_sentence_embeddings[cursor : cursor + count]
            cursor += count

        evidence_logits = self.evidence_head(self.dropout(sentence_embeddings)).squeeze(-1)
        sentence_mask = valid_sentence_mask.float().unsqueeze(-1)
        masked_sum = (sentence_embeddings * sentence_mask).sum(dim=1)
        masked_denom = sentence_mask.sum(dim=1).clamp_min(1.0)
        document_summary = masked_sum / masked_denom

        encoded_pairs = self.encoder(input_ids=pair_input_ids, attention_mask=pair_attention_mask)
        pair_embedding = masked_mean_pool(encoded_pairs.last_hidden_state, pair_attention_mask)
        pair_embedding = self.pair_projector(self.dropout(pair_embedding))

        fused = torch.cat([document_summary, pair_embedding], dim=-1)
        fused = self.dropout(fused)

        relation_logits = self.relation_head(fused)
        novelty_logits = self.novelty_head(fused) if self.novelty_head is not None else None

        loss = None
        if relation_labels is not None:
            relation_loss = F.cross_entropy(
                relation_logits,
                relation_labels,
                weight=self.relation_class_weights,
            )
            loss = self.relation_loss_weight * relation_loss
            if (
                self.relation_group_head is not None
                and relation_group_labels is not None
                and self.relation_group_loss_weight > 0.0
            ):
                relation_group_logits = self.relation_group_head(fused)
                relation_group_loss = F.cross_entropy(relation_group_logits, relation_group_labels)
                loss = loss + (self.relation_group_loss_weight * relation_group_loss)
            if evidence_targets is not None:
                evidence_loss = F.binary_cross_entropy_with_logits(
                    evidence_logits[valid_sentence_mask],
                    evidence_targets[valid_sentence_mask],
                )
                loss = loss + (self.evidence_loss_weight * evidence_loss)
            if novelty_logits is not None and novelty_labels is not None and (novelty_labels != -100).any():
                valid = novelty_labels != -100
                novelty_loss = F.cross_entropy(
                    novelty_logits[valid],
                    novelty_labels[valid],
                    weight=self.novelty_class_weights,
                )
                loss = loss + (self.novelty_loss_weight * novelty_loss)

        return ForwardOutput(
            loss=loss,
            relation_logits=relation_logits,
            novelty_logits=novelty_logits,
            evidence_logits=evidence_logits,
        )


class EvidenceFirstModule(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        relation_count: int,
        novelty_count: int,
        relation_group_count: int,
        max_evidence_sentences: int,
        hidden_size: int,
        tokenizer,
        use_knowledge: bool = False,
        use_evidence_summary: bool = True,
        use_pair_embedding: bool = True,
        relation_class_weights: torch.Tensor | None = None,
        novelty_class_weights: torch.Tensor | None = None,
        relation_loss_weight: float = 1.0,
        evidence_loss_weight: float = 1.0,
        novelty_loss_weight: float = 1.0,
        relation_group_loss_weight: float = 0.0,
        multi_evidence_loss_weight: float = 1.0,
        local_files_only: bool = False,
        allow_simple_fallback: bool = True,
    ) -> None:
        super().__init__()
        if not use_evidence_summary and not use_pair_embedding:
            raise ValueError("EvidenceFirstModule requires at least one active feature source.")
        if use_knowledge and not use_evidence_summary:
            raise ValueError("Knowledge features require evidence summary to be enabled.")
        self.encoder = load_encoder(
            encoder_name=encoder_name,
            hidden_size=hidden_size,
            tokenizer=tokenizer,
            local_files_only=local_files_only,
            allow_simple_fallback=allow_simple_fallback,
        )
        hidden_size = int(self.encoder.config.hidden_size)
        self.max_evidence_sentences = max_evidence_sentences
        self.use_knowledge = use_knowledge
        self.use_evidence_summary = use_evidence_summary
        self.use_pair_embedding = use_pair_embedding
        self.dropout = nn.Dropout(0.1)
        self.evidence_head = nn.Linear(hidden_size, 1)
        self.pair_projector = nn.Linear(hidden_size, hidden_size)
        self.register_buffer("relation_class_weights", relation_class_weights)
        self.register_buffer("novelty_class_weights", novelty_class_weights)
        self.relation_loss_weight = relation_loss_weight
        self.evidence_loss_weight = evidence_loss_weight
        self.novelty_loss_weight = novelty_loss_weight
        self.relation_group_loss_weight = relation_group_loss_weight
        self.multi_evidence_loss_weight = max(1.0, multi_evidence_loss_weight)
        fusion_size = 0
        if use_evidence_summary:
            fusion_size += hidden_size
        if use_pair_embedding:
            fusion_size += hidden_size
        if use_knowledge:
            fusion_size += hidden_size
            self.knowledge_projector = nn.Linear(hidden_size, hidden_size)
        else:
            self.knowledge_projector = None
        self.relation_head = nn.Linear(fusion_size, relation_count)
        self.relation_group_head = nn.Linear(fusion_size, relation_group_count) if relation_group_count > 0 else None
        self.novelty_head = nn.Linear(fusion_size, novelty_count) if novelty_count > 0 else None

    def _sample_loss_weights(self, evidence_targets: torch.Tensor | None, batch_size: int) -> torch.Tensor | None:
        if evidence_targets is None or self.multi_evidence_loss_weight <= 1.0:
            return None
        weights = evidence_targets.new_ones((batch_size,))
        multi_evidence = evidence_targets.sum(dim=1) > 1.5
        weights = torch.where(
            multi_evidence,
            weights * self.multi_evidence_loss_weight,
            weights,
        )
        return weights

    @staticmethod
    def _weighted_mean(losses: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
        if weights is None:
            return losses.mean()
        return (losses * weights).sum() / weights.sum().clamp_min(1e-8)

    def _relation_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        if sample_weights is None:
            return F.cross_entropy(logits, labels, weight=self.relation_class_weights)
        losses = F.cross_entropy(logits, labels, weight=self.relation_class_weights, reduction="none")
        return self._weighted_mean(losses, sample_weights)

    def _novelty_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        if sample_weights is None:
            return F.cross_entropy(logits, labels, weight=self.novelty_class_weights)
        losses = F.cross_entropy(logits, labels, weight=self.novelty_class_weights, reduction="none")
        return self._weighted_mean(losses, sample_weights)

    def _evidence_loss(
        self,
        evidence_logits: torch.Tensor,
        evidence_targets: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
        sample_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        if sample_weights is None:
            return F.binary_cross_entropy_with_logits(
                evidence_logits[valid_sentence_mask],
                evidence_targets[valid_sentence_mask],
            )
        per_sentence = F.binary_cross_entropy_with_logits(
            evidence_logits,
            evidence_targets,
            reduction="none",
        )
        valid_float = valid_sentence_mask.float()
        per_sample = (per_sentence * valid_float).sum(dim=1) / valid_float.sum(dim=1).clamp_min(1.0)
        return self._weighted_mean(per_sample, sample_weights)

    def forward(
        self,
        sentence_input_ids: torch.Tensor,
        sentence_attention_mask: torch.Tensor,
        pair_input_ids: torch.Tensor,
        pair_attention_mask: torch.Tensor,
        sentence_counts: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
        relation_labels: torch.Tensor | None = None,
        relation_group_labels: torch.Tensor | None = None,
        novelty_labels: torch.Tensor | None = None,
        evidence_targets: torch.Tensor | None = None,
        evidence_mask_override: torch.Tensor | None = None,
        sentence_graph: torch.Tensor | None = None,
        **_: Any,
    ) -> ForwardOutput:
        batch_size, max_sentences = valid_sentence_mask.shape
        encoded_sentences = self.encoder(
            input_ids=sentence_input_ids,
            attention_mask=sentence_attention_mask,
        )
        flat_sentence_embeddings = masked_mean_pool(
            encoded_sentences.last_hidden_state,
            sentence_attention_mask,
        )
        sentence_embeddings = flat_sentence_embeddings.new_zeros(
            (batch_size, max_sentences, flat_sentence_embeddings.size(-1))
        )
        cursor = 0
        for batch_index, count in enumerate(sentence_counts.tolist()):
            if count == 0:
                continue
            sentence_embeddings[batch_index, :count] = flat_sentence_embeddings[cursor : cursor + count]
            cursor += count

        evidence_logits = self.evidence_head(self.dropout(sentence_embeddings)).squeeze(-1)
        if evidence_mask_override is not None:
            override_mask = evidence_mask_override.float() * valid_sentence_mask.float()
            override_sums = override_mask.sum(dim=1, keepdim=True)
            fallback_weights = masked_softmax(evidence_logits, valid_sentence_mask)
            evidence_weights = torch.where(
                override_sums > 0,
                override_mask / override_sums.clamp_min(1e-8),
                fallback_weights,
            )
        else:
            evidence_weights = masked_softmax(evidence_logits, valid_sentence_mask)
        evidence_summary = torch.sum(sentence_embeddings * evidence_weights.unsqueeze(-1), dim=1)

        encoded_pairs = self.encoder(input_ids=pair_input_ids, attention_mask=pair_attention_mask)
        pair_embedding = masked_mean_pool(encoded_pairs.last_hidden_state, pair_attention_mask)
        pair_embedding = self.pair_projector(self.dropout(pair_embedding))

        features = []
        if self.use_evidence_summary:
            features.append(evidence_summary)
        if self.use_pair_embedding:
            features.append(pair_embedding)
        if self.use_knowledge and self.knowledge_projector is not None:
            knowledge_features = self.knowledge_projector(evidence_summary)
            features.append(knowledge_features)
        fused = torch.cat(features, dim=-1)
        fused = self.dropout(fused)

        relation_logits = self.relation_head(fused)
        novelty_logits = self.novelty_head(fused) if self.novelty_head is not None else None

        loss = None
        if relation_labels is not None:
            sample_weights = self._sample_loss_weights(
                evidence_targets=evidence_targets,
                batch_size=relation_labels.size(0),
            )
            relation_loss = self._relation_loss(relation_logits, relation_labels, sample_weights)
            loss = self.relation_loss_weight * relation_loss
            if (
                self.relation_group_head is not None
                and relation_group_labels is not None
                and self.relation_group_loss_weight > 0.0
            ):
                relation_group_logits = self.relation_group_head(fused)
                relation_group_loss = F.cross_entropy(relation_group_logits, relation_group_labels)
                loss = loss + (self.relation_group_loss_weight * relation_group_loss)
            if evidence_targets is not None:
                evidence_loss = self._evidence_loss(
                    evidence_logits=evidence_logits,
                    evidence_targets=evidence_targets,
                    valid_sentence_mask=valid_sentence_mask,
                    sample_weights=sample_weights,
                )
                loss = loss + (self.evidence_loss_weight * evidence_loss)
            if novelty_logits is not None and novelty_labels is not None and (novelty_labels != -100).any():
                valid = novelty_labels != -100
                valid_weights = sample_weights[valid] if sample_weights is not None else None
                novelty_loss = self._novelty_loss(
                    novelty_logits[valid],
                    novelty_labels[valid],
                    valid_weights,
                )
                loss = loss + (self.novelty_loss_weight * novelty_loss)

        return ForwardOutput(
            loss=loss,
            relation_logits=relation_logits,
            novelty_logits=novelty_logits,
            evidence_logits=evidence_logits,
        )


class UtilityAwareEvidenceModule(EvidenceFirstModule):
    def __init__(
        self,
        encoder_name: str,
        relation_count: int,
        novelty_count: int,
        relation_group_count: int,
        max_evidence_sentences: int,
        hidden_size: int,
        tokenizer,
        utility_top_k: int,
        utility_reranker_hidden_size: int,
        utility_reranker_enabled: bool = True,
        use_knowledge: bool = False,
        use_evidence_summary: bool = True,
        use_pair_embedding: bool = True,
        relation_class_weights: torch.Tensor | None = None,
        novelty_class_weights: torch.Tensor | None = None,
        relation_loss_weight: float = 1.0,
        evidence_loss_weight: float = 1.0,
        novelty_loss_weight: float = 1.0,
        relation_group_loss_weight: float = 0.0,
        multi_evidence_loss_weight: float = 1.0,
        utility_counterfactual_enabled: bool = False,
        utility_sufficiency_loss_weight: float = 0.0,
        utility_necessity_loss_weight: float = 0.0,
        utility_distractor_loss_weight: float = 0.0,
        utility_margin: float = 0.2,
        evidence_summary_top_k: int = 0,
        evidence_interaction_enabled: bool = False,
        evidence_interaction_top_k: int = 0,
        evidence_interaction_heads: int = 4,
        evidence_interaction_min_active_sentences: int = 1,
        evidence_interaction_active_weight_threshold: float = 0.0,
        evidence_graph_enabled: bool = False,
        local_files_only: bool = False,
        allow_simple_fallback: bool = True,
    ) -> None:
        super().__init__(
            encoder_name=encoder_name,
            relation_count=relation_count,
            novelty_count=novelty_count,
            relation_group_count=relation_group_count,
            max_evidence_sentences=max_evidence_sentences,
            hidden_size=hidden_size,
            tokenizer=tokenizer,
            use_knowledge=use_knowledge,
            use_evidence_summary=use_evidence_summary,
            use_pair_embedding=use_pair_embedding,
            relation_class_weights=relation_class_weights,
            novelty_class_weights=novelty_class_weights,
            relation_loss_weight=relation_loss_weight,
            evidence_loss_weight=evidence_loss_weight,
            novelty_loss_weight=novelty_loss_weight,
            relation_group_loss_weight=relation_group_loss_weight,
            multi_evidence_loss_weight=multi_evidence_loss_weight,
            local_files_only=local_files_only,
            allow_simple_fallback=allow_simple_fallback,
        )
        self.utility_top_k = max(1, utility_top_k)
        self.utility_reranker_enabled = utility_reranker_enabled
        self.utility_counterfactual_enabled = utility_counterfactual_enabled
        self.utility_sufficiency_loss_weight = utility_sufficiency_loss_weight
        self.utility_necessity_loss_weight = utility_necessity_loss_weight
        self.utility_distractor_loss_weight = utility_distractor_loss_weight
        self.utility_margin = utility_margin
        self.evidence_summary_top_k = max(0, evidence_summary_top_k)
        encoder_hidden_size = int(self.encoder.config.hidden_size)
        self.evidence_interaction_enabled = evidence_interaction_enabled
        self.evidence_interaction_top_k = max(1, evidence_interaction_top_k or max_evidence_sentences)
        self.evidence_interaction_min_active_sentences = max(1, evidence_interaction_min_active_sentences)
        self.evidence_interaction_active_weight_threshold = max(0.0, evidence_interaction_active_weight_threshold)
        self.evidence_graph_enabled = evidence_graph_enabled
        interaction_heads = max(1, evidence_interaction_heads)
        if encoder_hidden_size % interaction_heads != 0:
            interaction_heads = 1
        reranker_input_size = (encoder_hidden_size * 2) + 1
        self.utility_reranker = nn.Sequential(
            nn.Linear(reranker_input_size, utility_reranker_hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(utility_reranker_hidden_size, 1),
        )
        if self.evidence_interaction_enabled:
            self.evidence_interaction_layer = nn.TransformerEncoderLayer(
                d_model=encoder_hidden_size,
                nhead=interaction_heads,
                dim_feedforward=encoder_hidden_size * 2,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
            )
            self.evidence_interaction_norm = nn.LayerNorm(encoder_hidden_size)
            interaction_gate_input_size = (encoder_hidden_size * 3) + 1
            self.evidence_interaction_weight_gate = nn.Sequential(
                nn.Linear(interaction_gate_input_size, utility_reranker_hidden_size),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(utility_reranker_hidden_size, 1),
            )
            self.evidence_interaction_summary_gate = nn.Sequential(
                nn.Linear(encoder_hidden_size * 3, utility_reranker_hidden_size),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(utility_reranker_hidden_size, 1),
            )
        else:
            self.evidence_interaction_layer = None
            self.evidence_interaction_norm = None
            self.evidence_interaction_weight_gate = None
            self.evidence_interaction_summary_gate = None
        if self.evidence_graph_enabled:
            self.evidence_graph_gate = nn.Sequential(
                nn.Linear(encoder_hidden_size * 3, utility_reranker_hidden_size),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(utility_reranker_hidden_size, 1),
            )
            self.evidence_graph_norm = nn.LayerNorm(encoder_hidden_size)
        else:
            self.evidence_graph_gate = None
            self.evidence_graph_norm = None

    def _build_sentence_embeddings(
        self,
        sentence_input_ids: torch.Tensor,
        sentence_attention_mask: torch.Tensor,
        sentence_counts: torch.Tensor,
        max_sentences: int,
    ) -> torch.Tensor:
        encoded_sentences = self.encoder(
            input_ids=sentence_input_ids,
            attention_mask=sentence_attention_mask,
        )
        flat_sentence_embeddings = masked_mean_pool(
            encoded_sentences.last_hidden_state,
            sentence_attention_mask,
        )
        sentence_embeddings = flat_sentence_embeddings.new_zeros(
            (sentence_counts.size(0), max_sentences, flat_sentence_embeddings.size(-1))
        )
        cursor = 0
        for batch_index, count in enumerate(sentence_counts.tolist()):
            if count == 0:
                continue
            sentence_embeddings[batch_index, :count] = flat_sentence_embeddings[cursor : cursor + count]
            cursor += count
        return sentence_embeddings

    def _build_pair_embedding(
        self,
        pair_input_ids: torch.Tensor,
        pair_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        encoded_pairs = self.encoder(input_ids=pair_input_ids, attention_mask=pair_attention_mask)
        pair_embedding = masked_mean_pool(encoded_pairs.last_hidden_state, pair_attention_mask)
        return self.pair_projector(self.dropout(pair_embedding))

    def _compute_evidence_logits(
        self,
        sentence_embeddings: torch.Tensor,
        pair_embedding: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
    ) -> torch.Tensor:
        coarse_evidence_logits = self.evidence_head(self.dropout(sentence_embeddings)).squeeze(-1)
        top_k = min(self.utility_top_k, valid_sentence_mask.size(1))
        masked_coarse_logits = coarse_evidence_logits.masked_fill(~valid_sentence_mask, -1e9)
        candidate_indices = torch.topk(masked_coarse_logits, k=top_k, dim=1).indices
        candidate_index_expanded = candidate_indices.unsqueeze(-1).expand(-1, -1, sentence_embeddings.size(-1))
        candidate_embeddings = torch.gather(sentence_embeddings, 1, candidate_index_expanded)
        candidate_scores = torch.gather(coarse_evidence_logits, 1, candidate_indices)
        repeated_pair_embedding = pair_embedding.unsqueeze(1).expand(-1, top_k, -1)
        reranker_inputs = torch.cat(
            [
                candidate_embeddings,
                repeated_pair_embedding,
                candidate_scores.unsqueeze(-1),
            ],
            dim=-1,
        )
        utility_adjustments = self.utility_reranker(self.dropout(reranker_inputs)).squeeze(-1)
        evidence_logits = coarse_evidence_logits.clone()
        if self.utility_reranker_enabled:
            evidence_logits.scatter_add_(1, candidate_indices, utility_adjustments)
        return evidence_logits

    def _apply_evidence_graph(
        self,
        sentence_embeddings: torch.Tensor,
        pair_embedding: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
        sentence_graph: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            not self.evidence_graph_enabled
            or self.evidence_graph_gate is None
            or self.evidence_graph_norm is None
            or sentence_graph is None
        ):
            return sentence_embeddings
        graph = sentence_graph.float()
        graph = graph * valid_sentence_mask.unsqueeze(1).float() * valid_sentence_mask.unsqueeze(2).float()
        graph = graph / graph.sum(dim=-1, keepdim=True).clamp_min(1.0)
        graph_message = torch.bmm(graph, sentence_embeddings)
        repeated_pair_embedding = pair_embedding.unsqueeze(1).expand(-1, sentence_embeddings.size(1), -1)
        gate_inputs = torch.cat([sentence_embeddings, graph_message, repeated_pair_embedding], dim=-1)
        gate = torch.sigmoid(self.evidence_graph_gate(self.dropout(gate_inputs)))
        enhanced = (gate * graph_message) + ((1.0 - gate) * sentence_embeddings)
        enhanced = self.evidence_graph_norm(enhanced + sentence_embeddings)
        return torch.where(valid_sentence_mask.unsqueeze(-1), enhanced, sentence_embeddings)

    def _compute_task_logits(
        self,
        sentence_embeddings: torch.Tensor,
        pair_embedding: torch.Tensor,
        evidence_logits: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
        sentence_graph: torch.Tensor | None = None,
        evidence_mask_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        sentence_embeddings = self._apply_evidence_graph(
            sentence_embeddings=sentence_embeddings,
            pair_embedding=pair_embedding,
            valid_sentence_mask=valid_sentence_mask,
            sentence_graph=sentence_graph,
        )
        if evidence_mask_override is not None:
            override_mask = evidence_mask_override.float() * valid_sentence_mask.float()
            override_sums = override_mask.sum(dim=1, keepdim=True)
            fallback_weights = masked_softmax(evidence_logits, valid_sentence_mask)
            evidence_weights = torch.where(
                override_sums > 0,
                override_mask / override_sums.clamp_min(1e-8),
                fallback_weights,
            )
        else:
            summary_mask = valid_sentence_mask
            if self.evidence_summary_top_k > 0:
                top_k = min(self.evidence_summary_top_k, valid_sentence_mask.size(1))
                ranked_logits = evidence_logits.masked_fill(~valid_sentence_mask, -1e9)
                summary_indices = torch.topk(ranked_logits, k=top_k, dim=1).indices
                summary_mask = torch.zeros_like(valid_sentence_mask)
                summary_mask.scatter_(1, summary_indices, True)
                summary_mask = summary_mask & valid_sentence_mask
            evidence_weights = masked_softmax(evidence_logits, summary_mask)

        evidence_summary = torch.sum(sentence_embeddings * evidence_weights.unsqueeze(-1), dim=1)
        if (
            self.evidence_interaction_enabled
            and self.evidence_interaction_layer is not None
            and self.evidence_interaction_norm is not None
            and self.evidence_interaction_weight_gate is not None
            and self.evidence_interaction_summary_gate is not None
        ):
            top_k = min(self.evidence_interaction_top_k, valid_sentence_mask.size(1))
            interaction_scores = evidence_weights.masked_fill(~valid_sentence_mask, -1.0)
            interaction_indices = torch.topk(interaction_scores, k=top_k, dim=1).indices
            interaction_index_expanded = interaction_indices.unsqueeze(-1).expand(-1, -1, sentence_embeddings.size(-1))
            interaction_embeddings = torch.gather(sentence_embeddings, 1, interaction_index_expanded)
            interaction_valid = torch.gather(valid_sentence_mask, 1, interaction_indices)
            interacted = self.evidence_interaction_layer(
                interaction_embeddings,
                src_key_padding_mask=~interaction_valid,
            )
            interacted = self.evidence_interaction_norm(interacted + interaction_embeddings)
            interaction_weights = torch.gather(evidence_weights, 1, interaction_indices)
            interaction_weights = interaction_weights * interaction_valid.float()
            repeated_pair_embedding = pair_embedding.unsqueeze(1).expand(-1, top_k, -1)
            interaction_gate_inputs = torch.cat(
                [
                    interacted,
                    interaction_embeddings,
                    repeated_pair_embedding,
                    interaction_weights.unsqueeze(-1),
                ],
                dim=-1,
            )
            interaction_logits = self.evidence_interaction_weight_gate(
                self.dropout(interaction_gate_inputs)
            ).squeeze(-1)
            interaction_weights = masked_softmax(interaction_logits, interaction_valid)
            interaction_summary = torch.sum(interacted * interaction_weights.unsqueeze(-1), dim=1)
            summary_gate_inputs = torch.cat([evidence_summary, interaction_summary, pair_embedding], dim=-1)
            summary_gate = torch.sigmoid(self.evidence_interaction_summary_gate(summary_gate_inputs))
            gated_summary = (summary_gate * interaction_summary) + ((1.0 - summary_gate) * evidence_summary)
            active_interaction_mask = interaction_valid & (
                torch.gather(evidence_weights, 1, interaction_indices) >= self.evidence_interaction_active_weight_threshold
            )
            active_interaction_count = active_interaction_mask.sum(dim=1, keepdim=True)
            has_interaction_evidence = interaction_valid.any(dim=1, keepdim=True)
            interaction_eligible = has_interaction_evidence & (
                active_interaction_count >= self.evidence_interaction_min_active_sentences
            )
            evidence_summary = torch.where(interaction_eligible, gated_summary, evidence_summary)
        features = []
        if self.use_evidence_summary:
            features.append(evidence_summary)
        if self.use_pair_embedding:
            features.append(pair_embedding)
        if self.use_knowledge and self.knowledge_projector is not None:
            knowledge_features = self.knowledge_projector(evidence_summary)
            features.append(knowledge_features)
        fused = torch.cat(features, dim=-1)
        fused = self.dropout(fused)
        relation_logits = self.relation_head(fused)
        novelty_logits = self.novelty_head(fused) if self.novelty_head is not None else None
        return relation_logits, novelty_logits, fused

    def _build_counterfactual_masks(
        self,
        evidence_targets: torch.Tensor,
        evidence_logits: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        evidence_mask = (evidence_targets > 0.5) & valid_sentence_mask
        evidence_dropped_mask = valid_sentence_mask & ~evidence_mask
        distractor_mask = torch.zeros_like(evidence_mask)
        for row_index in range(valid_sentence_mask.size(0)):
            target_count = int(evidence_mask[row_index].sum().item())
            available_count = int(evidence_dropped_mask[row_index].sum().item())
            if target_count <= 0 or available_count <= 0:
                continue
            distractor_k = min(target_count, available_count)
            distractor_scores = evidence_logits[row_index].masked_fill(~evidence_dropped_mask[row_index], -1e9)
            distractor_indices = torch.topk(distractor_scores, k=distractor_k, dim=0).indices
            distractor_mask[row_index, distractor_indices] = True
        return evidence_mask, evidence_dropped_mask, distractor_mask

    @staticmethod
    def _gather_label_scores(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return logits.gather(1, labels.unsqueeze(1)).squeeze(1)

    def _margin_drop_loss(
        self,
        base_logits: torch.Tensor,
        counterfactual_logits: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base_scores = self._gather_label_scores(base_logits, labels).detach()
        counterfactual_scores = self._gather_label_scores(counterfactual_logits, labels)
        losses = F.relu(self.utility_margin - (base_scores - counterfactual_scores))
        return self._weighted_mean(losses, sample_weights)

    def forward(
        self,
        sentence_input_ids: torch.Tensor,
        sentence_attention_mask: torch.Tensor,
        pair_input_ids: torch.Tensor,
        pair_attention_mask: torch.Tensor,
        sentence_counts: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
        relation_labels: torch.Tensor | None = None,
        relation_group_labels: torch.Tensor | None = None,
        novelty_labels: torch.Tensor | None = None,
        evidence_targets: torch.Tensor | None = None,
        evidence_mask_override: torch.Tensor | None = None,
        sentence_graph: torch.Tensor | None = None,
        **_: Any,
    ) -> ForwardOutput:
        batch_size, max_sentences = valid_sentence_mask.shape
        sentence_embeddings = self._build_sentence_embeddings(
            sentence_input_ids=sentence_input_ids,
            sentence_attention_mask=sentence_attention_mask,
            sentence_counts=sentence_counts,
            max_sentences=max_sentences,
        )
        pair_embedding = self._build_pair_embedding(
            pair_input_ids=pair_input_ids,
            pair_attention_mask=pair_attention_mask,
        )
        evidence_logits = self._compute_evidence_logits(
            sentence_embeddings=sentence_embeddings,
            pair_embedding=pair_embedding,
            valid_sentence_mask=valid_sentence_mask,
        )
        relation_logits, novelty_logits, fused = self._compute_task_logits(
            sentence_embeddings=sentence_embeddings,
            pair_embedding=pair_embedding,
            evidence_logits=evidence_logits,
            valid_sentence_mask=valid_sentence_mask,
            sentence_graph=sentence_graph,
            evidence_mask_override=evidence_mask_override,
        )

        loss = None
        if relation_labels is not None:
            sample_weights = self._sample_loss_weights(
                evidence_targets=evidence_targets,
                batch_size=relation_labels.size(0),
            )
            relation_loss = self._relation_loss(relation_logits, relation_labels, sample_weights)
            loss = self.relation_loss_weight * relation_loss
            if (
                self.relation_group_head is not None
                and relation_group_labels is not None
                and self.relation_group_loss_weight > 0.0
            ):
                relation_group_logits = self.relation_group_head(fused)
                relation_group_loss = F.cross_entropy(relation_group_logits, relation_group_labels)
                loss = loss + (self.relation_group_loss_weight * relation_group_loss)
            if evidence_targets is not None:
                evidence_loss = self._evidence_loss(
                    evidence_logits=evidence_logits,
                    evidence_targets=evidence_targets,
                    valid_sentence_mask=valid_sentence_mask,
                    sample_weights=sample_weights,
                )
                loss = loss + (self.evidence_loss_weight * evidence_loss)
            if novelty_logits is not None and novelty_labels is not None and (novelty_labels != -100).any():
                valid = novelty_labels != -100
                valid_weights = sample_weights[valid] if sample_weights is not None else None
                novelty_loss = self._novelty_loss(
                    novelty_logits[valid],
                    novelty_labels[valid],
                    valid_weights,
                )
                loss = loss + (self.novelty_loss_weight * novelty_loss)
            if self.utility_counterfactual_enabled and evidence_targets is not None:
                evidence_only_mask, evidence_dropped_mask, distractor_mask = self._build_counterfactual_masks(
                    evidence_targets=evidence_targets,
                    evidence_logits=evidence_logits,
                    valid_sentence_mask=valid_sentence_mask,
                )
                if self.utility_sufficiency_loss_weight > 0.0:
                    sufficiency_examples = evidence_only_mask.any(dim=1)
                    if sufficiency_examples.any():
                        suff_relation_logits, suff_novelty_logits, _ = self._compute_task_logits(
                            sentence_embeddings=sentence_embeddings,
                            pair_embedding=pair_embedding,
                            evidence_logits=evidence_logits,
                            valid_sentence_mask=valid_sentence_mask,
                            sentence_graph=sentence_graph,
                            evidence_mask_override=evidence_only_mask,
                        )
                        sufficiency_weights = (
                            sample_weights[sufficiency_examples] if sample_weights is not None else None
                        )
                        sufficiency_loss = self._relation_loss(
                            suff_relation_logits[sufficiency_examples],
                            relation_labels[sufficiency_examples],
                            sufficiency_weights,
                        )
                        if (
                            suff_novelty_logits is not None
                            and novelty_labels is not None
                            and (novelty_labels != -100).any()
                        ):
                            sufficiency_valid = sufficiency_examples & (novelty_labels != -100)
                            if sufficiency_valid.any():
                                sufficiency_valid_weights = (
                                    sample_weights[sufficiency_valid] if sample_weights is not None else None
                                )
                                sufficiency_loss = sufficiency_loss + (
                                    self.novelty_loss_weight
                                    * self._novelty_loss(
                                        suff_novelty_logits[sufficiency_valid],
                                        novelty_labels[sufficiency_valid],
                                        sufficiency_valid_weights,
                                    )
                                )
                        loss = loss + (self.utility_sufficiency_loss_weight * sufficiency_loss)
                if self.utility_necessity_loss_weight > 0.0:
                    necessity_examples = evidence_only_mask.any(dim=1) & evidence_dropped_mask.any(dim=1)
                    if necessity_examples.any():
                        dropped_relation_logits, dropped_novelty_logits, _ = self._compute_task_logits(
                            sentence_embeddings=sentence_embeddings,
                            pair_embedding=pair_embedding,
                            evidence_logits=evidence_logits,
                            valid_sentence_mask=valid_sentence_mask,
                            sentence_graph=sentence_graph,
                            evidence_mask_override=evidence_dropped_mask,
                        )
                        necessity_loss = self._margin_drop_loss(
                            base_logits=relation_logits[necessity_examples],
                            counterfactual_logits=dropped_relation_logits[necessity_examples],
                            labels=relation_labels[necessity_examples],
                            sample_weights=sample_weights[necessity_examples] if sample_weights is not None else None,
                        )
                        if (
                            dropped_novelty_logits is not None
                            and novelty_logits is not None
                            and novelty_labels is not None
                        ):
                            necessity_valid = necessity_examples & (novelty_labels != -100)
                            if necessity_valid.any():
                                necessity_loss = necessity_loss + (
                                    self.novelty_loss_weight
                                    * self._margin_drop_loss(
                                        base_logits=novelty_logits[necessity_valid],
                                        counterfactual_logits=dropped_novelty_logits[necessity_valid],
                                        labels=novelty_labels[necessity_valid],
                                        sample_weights=(
                                            sample_weights[necessity_valid] if sample_weights is not None else None
                                        ),
                                    )
                                )
                        loss = loss + (self.utility_necessity_loss_weight * necessity_loss)
                if self.utility_distractor_loss_weight > 0.0:
                    distractor_examples = distractor_mask.any(dim=1)
                    if distractor_examples.any():
                        distractor_relation_logits, distractor_novelty_logits, _ = self._compute_task_logits(
                            sentence_embeddings=sentence_embeddings,
                            pair_embedding=pair_embedding,
                            evidence_logits=evidence_logits,
                            valid_sentence_mask=valid_sentence_mask,
                            sentence_graph=sentence_graph,
                            evidence_mask_override=distractor_mask,
                        )
                        distractor_loss = self._margin_drop_loss(
                            base_logits=relation_logits[distractor_examples],
                            counterfactual_logits=distractor_relation_logits[distractor_examples],
                            labels=relation_labels[distractor_examples],
                            sample_weights=sample_weights[distractor_examples] if sample_weights is not None else None,
                        )
                        if (
                            distractor_novelty_logits is not None
                            and novelty_logits is not None
                            and novelty_labels is not None
                        ):
                            distractor_valid = distractor_examples & (novelty_labels != -100)
                            if distractor_valid.any():
                                distractor_loss = distractor_loss + (
                                    self.novelty_loss_weight
                                    * self._margin_drop_loss(
                                        base_logits=novelty_logits[distractor_valid],
                                        counterfactual_logits=distractor_novelty_logits[distractor_valid],
                                        labels=novelty_labels[distractor_valid],
                                        sample_weights=(
                                            sample_weights[distractor_valid] if sample_weights is not None else None
                                        ),
                                    )
                                )
                        loss = loss + (self.utility_distractor_loss_weight * distractor_loss)

        return ForwardOutput(
            loss=loss,
            relation_logits=relation_logits,
            novelty_logits=novelty_logits,
            evidence_logits=evidence_logits,
        )


class PriorConcatEvidenceModule(UtilityAwareEvidenceModule):
    def __init__(
        self,
        encoder_name: str,
        relation_count: int,
        novelty_count: int,
        relation_group_count: int,
        max_evidence_sentences: int,
        hidden_size: int,
        tokenizer,
        utility_top_k: int,
        utility_reranker_hidden_size: int,
        use_knowledge: bool = False,
        use_evidence_summary: bool = True,
        use_pair_embedding: bool = True,
        relation_class_weights: torch.Tensor | None = None,
        novelty_class_weights: torch.Tensor | None = None,
        relation_loss_weight: float = 1.0,
        evidence_loss_weight: float = 1.0,
        novelty_loss_weight: float = 1.0,
        relation_group_loss_weight: float = 0.0,
        multi_evidence_loss_weight: float = 1.0,
        consistency_loss_weight: float = 0.0,
        evidence_summary_top_k: int = 0,
        local_files_only: bool = False,
        allow_simple_fallback: bool = True,
    ) -> None:
        super().__init__(
            encoder_name=encoder_name,
            relation_count=relation_count,
            novelty_count=novelty_count,
            relation_group_count=relation_group_count,
            max_evidence_sentences=max_evidence_sentences,
            hidden_size=hidden_size,
            tokenizer=tokenizer,
            utility_top_k=utility_top_k,
            utility_reranker_hidden_size=utility_reranker_hidden_size,
            use_knowledge=use_knowledge,
            use_evidence_summary=use_evidence_summary,
            use_pair_embedding=use_pair_embedding,
            relation_class_weights=relation_class_weights,
            novelty_class_weights=novelty_class_weights,
            relation_loss_weight=relation_loss_weight,
            evidence_loss_weight=evidence_loss_weight,
            novelty_loss_weight=novelty_loss_weight,
            relation_group_loss_weight=relation_group_loss_weight,
            multi_evidence_loss_weight=multi_evidence_loss_weight,
            evidence_summary_top_k=evidence_summary_top_k,
            local_files_only=local_files_only,
            allow_simple_fallback=allow_simple_fallback,
        )
        encoder_hidden_size = int(self.encoder.config.hidden_size)
        fusion_size = encoder_hidden_size * 5
        self.consistency_loss_weight = consistency_loss_weight
        self.prior_pooler = nn.Sequential(
            nn.Linear(encoder_hidden_size * 2, utility_reranker_hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(utility_reranker_hidden_size, 1),
        )
        self.relation_head = nn.Linear(fusion_size, relation_count)
        self.relation_group_head = nn.Linear(fusion_size, relation_group_count) if relation_group_count > 0 else None
        self.novelty_head = nn.Linear(fusion_size, novelty_count) if novelty_count > 0 else None
        self.consistency_head = nn.Linear(fusion_size, 2)

    def _build_prior_embeddings(
        self,
        prior_input_ids: torch.Tensor,
        prior_attention_mask: torch.Tensor,
        prior_counts: torch.Tensor,
        max_prior_snippets: int,
    ) -> torch.Tensor:
        encoded_priors = self.encoder(input_ids=prior_input_ids, attention_mask=prior_attention_mask)
        flat_prior_embeddings = masked_mean_pool(encoded_priors.last_hidden_state, prior_attention_mask)
        prior_embeddings = flat_prior_embeddings.new_zeros(
            (prior_counts.size(0), max_prior_snippets, flat_prior_embeddings.size(-1))
        )
        cursor = 0
        for batch_index, count in enumerate(prior_counts.tolist()):
            if count == 0:
                continue
            prior_embeddings[batch_index, :count] = flat_prior_embeddings[cursor : cursor + count]
            cursor += count
        return prior_embeddings

    def _compute_evidence_summary(
        self,
        sentence_embeddings: torch.Tensor,
        evidence_logits: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
        evidence_mask_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if evidence_mask_override is not None:
            override_mask = evidence_mask_override.float() * valid_sentence_mask.float()
            override_sums = override_mask.sum(dim=1, keepdim=True)
            fallback_weights = masked_softmax(evidence_logits, valid_sentence_mask)
            evidence_weights = torch.where(
                override_sums > 0,
                override_mask / override_sums.clamp_min(1e-8),
                fallback_weights,
            )
        else:
            summary_mask = valid_sentence_mask
            if self.evidence_summary_top_k > 0:
                top_k = min(self.evidence_summary_top_k, valid_sentence_mask.size(1))
                ranked_logits = evidence_logits.masked_fill(~valid_sentence_mask, -1e9)
                summary_indices = torch.topk(ranked_logits, k=top_k, dim=1).indices
                summary_mask = torch.zeros_like(valid_sentence_mask)
                summary_mask.scatter_(1, summary_indices, True)
                summary_mask = summary_mask & valid_sentence_mask
            evidence_weights = masked_softmax(evidence_logits, summary_mask)
        return torch.sum(sentence_embeddings * evidence_weights.unsqueeze(-1), dim=1)

    def _pool_priors(
        self,
        prior_embeddings: torch.Tensor,
        pair_embedding: torch.Tensor,
        valid_prior_mask: torch.Tensor,
    ) -> torch.Tensor:
        repeated_pair_embedding = pair_embedding.unsqueeze(1).expand(-1, prior_embeddings.size(1), -1)
        prior_logits = self.prior_pooler(
            self.dropout(torch.cat([prior_embeddings, repeated_pair_embedding], dim=-1))
        ).squeeze(-1)
        prior_weights = masked_softmax(prior_logits, valid_prior_mask)
        prior_weights = prior_weights * valid_prior_mask.float()
        prior_weights = prior_weights / prior_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.sum(prior_embeddings * prior_weights.unsqueeze(-1), dim=1)

    def forward(
        self,
        sentence_input_ids: torch.Tensor,
        sentence_attention_mask: torch.Tensor,
        pair_input_ids: torch.Tensor,
        pair_attention_mask: torch.Tensor,
        sentence_counts: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
        prior_input_ids: torch.Tensor,
        prior_attention_mask: torch.Tensor,
        prior_counts: torch.Tensor,
        valid_prior_mask: torch.Tensor,
        relation_labels: torch.Tensor | None = None,
        relation_group_labels: torch.Tensor | None = None,
        novelty_labels: torch.Tensor | None = None,
        evidence_targets: torch.Tensor | None = None,
        consistency_labels: torch.Tensor | None = None,
        evidence_mask_override: torch.Tensor | None = None,
        **_: Any,
    ) -> ForwardOutput:
        batch_size, max_sentences = valid_sentence_mask.shape
        sentence_embeddings = self._build_sentence_embeddings(
            sentence_input_ids=sentence_input_ids,
            sentence_attention_mask=sentence_attention_mask,
            sentence_counts=sentence_counts,
            max_sentences=max_sentences,
        )
        pair_embedding = self._build_pair_embedding(
            pair_input_ids=pair_input_ids,
            pair_attention_mask=pair_attention_mask,
        )
        evidence_logits = self._compute_evidence_logits(
            sentence_embeddings=sentence_embeddings,
            pair_embedding=pair_embedding,
            valid_sentence_mask=valid_sentence_mask,
        )
        evidence_summary = self._compute_evidence_summary(
            sentence_embeddings=sentence_embeddings,
            evidence_logits=evidence_logits,
            valid_sentence_mask=valid_sentence_mask,
            evidence_mask_override=evidence_mask_override,
        )
        prior_embeddings = self._build_prior_embeddings(
            prior_input_ids=prior_input_ids,
            prior_attention_mask=prior_attention_mask,
            prior_counts=prior_counts,
            max_prior_snippets=valid_prior_mask.size(1),
        )
        prior_summary = self._pool_priors(
            prior_embeddings=prior_embeddings,
            pair_embedding=pair_embedding,
            valid_prior_mask=valid_prior_mask,
        )
        fused = torch.cat(
            [
                evidence_summary,
                pair_embedding,
                prior_summary,
                torch.abs(evidence_summary - prior_summary),
                evidence_summary * prior_summary,
            ],
            dim=-1,
        )
        fused = self.dropout(fused)
        relation_logits = self.relation_head(fused)
        novelty_logits = self.novelty_head(fused) if self.novelty_head is not None else None
        consistency_logits = self.consistency_head(fused)

        loss = None
        if relation_labels is not None:
            relation_loss = F.cross_entropy(
                relation_logits,
                relation_labels,
                weight=self.relation_class_weights,
            )
            loss = self.relation_loss_weight * relation_loss
            if (
                self.relation_group_head is not None
                and relation_group_labels is not None
                and self.relation_group_loss_weight > 0.0
            ):
                relation_group_logits = self.relation_group_head(fused)
                relation_group_loss = F.cross_entropy(relation_group_logits, relation_group_labels)
                loss = loss + (self.relation_group_loss_weight * relation_group_loss)
            if evidence_targets is not None:
                evidence_loss = F.binary_cross_entropy_with_logits(
                    evidence_logits[valid_sentence_mask],
                    evidence_targets[valid_sentence_mask],
                )
                loss = loss + (self.evidence_loss_weight * evidence_loss)
            if novelty_logits is not None and novelty_labels is not None and (novelty_labels != -100).any():
                valid = novelty_labels != -100
                novelty_loss = F.cross_entropy(
                    novelty_logits[valid],
                    novelty_labels[valid],
                    weight=self.novelty_class_weights,
                )
                loss = loss + (self.novelty_loss_weight * novelty_loss)
            if consistency_labels is not None and self.consistency_loss_weight > 0.0:
                valid_consistency = consistency_labels != -100
                if valid_consistency.any():
                    consistency_loss = F.cross_entropy(
                        consistency_logits[valid_consistency],
                        consistency_labels[valid_consistency],
                    )
                    loss = loss + (self.consistency_loss_weight * consistency_loss)

        return ForwardOutput(
            loss=loss,
            relation_logits=relation_logits,
            novelty_logits=novelty_logits,
            evidence_logits=evidence_logits,
            consistency_logits=consistency_logits,
        )


class PriorGuidedConflictLiteModule(PriorConcatEvidenceModule):
    def __init__(
        self,
        encoder_name: str,
        relation_count: int,
        novelty_count: int,
        relation_group_count: int,
        max_evidence_sentences: int,
        hidden_size: int,
        tokenizer,
        utility_top_k: int,
        utility_reranker_hidden_size: int,
        prior_attention_heads: int,
        use_knowledge: bool = False,
        use_evidence_summary: bool = True,
        use_pair_embedding: bool = True,
        relation_class_weights: torch.Tensor | None = None,
        novelty_class_weights: torch.Tensor | None = None,
        relation_loss_weight: float = 1.0,
        evidence_loss_weight: float = 1.0,
        novelty_loss_weight: float = 1.0,
        relation_group_loss_weight: float = 0.0,
        multi_evidence_loss_weight: float = 1.0,
        consistency_loss_weight: float = 0.0,
        evidence_summary_top_k: int = 0,
        local_files_only: bool = False,
        allow_simple_fallback: bool = True,
    ) -> None:
        super().__init__(
            encoder_name=encoder_name,
            relation_count=relation_count,
            novelty_count=novelty_count,
            relation_group_count=relation_group_count,
            max_evidence_sentences=max_evidence_sentences,
            hidden_size=hidden_size,
            tokenizer=tokenizer,
            utility_top_k=utility_top_k,
            utility_reranker_hidden_size=utility_reranker_hidden_size,
            use_knowledge=use_knowledge,
            use_evidence_summary=use_evidence_summary,
            use_pair_embedding=use_pair_embedding,
            relation_class_weights=relation_class_weights,
            novelty_class_weights=novelty_class_weights,
            relation_loss_weight=relation_loss_weight,
            evidence_loss_weight=evidence_loss_weight,
            novelty_loss_weight=novelty_loss_weight,
            relation_group_loss_weight=relation_group_loss_weight,
            multi_evidence_loss_weight=multi_evidence_loss_weight,
            consistency_loss_weight=consistency_loss_weight,
            evidence_summary_top_k=evidence_summary_top_k,
            local_files_only=local_files_only,
            allow_simple_fallback=allow_simple_fallback,
        )
        encoder_hidden_size = int(self.encoder.config.hidden_size)
        attention_heads = max(1, prior_attention_heads)
        if encoder_hidden_size % attention_heads != 0:
            attention_heads = 1
        self.prior_cross_attention = nn.MultiheadAttention(
            embed_dim=encoder_hidden_size,
            num_heads=attention_heads,
            dropout=0.1,
            batch_first=True,
        )
        fusion_size = encoder_hidden_size * 6
        self.relation_head = nn.Linear(fusion_size, relation_count)
        self.relation_group_head = nn.Linear(fusion_size, relation_group_count) if relation_group_count > 0 else None
        self.novelty_head = nn.Linear(fusion_size, novelty_count) if novelty_count > 0 else None
        self.consistency_head = nn.Linear(fusion_size, 2)

    def _attend_prior_context(
        self,
        evidence_summary: torch.Tensor,
        prior_embeddings: torch.Tensor,
        valid_prior_mask: torch.Tensor,
    ) -> torch.Tensor:
        safe_prior_embeddings = prior_embeddings.clone()
        safe_prior_mask = valid_prior_mask.clone()
        no_prior = ~safe_prior_mask.any(dim=1)
        if no_prior.any():
            safe_prior_mask[no_prior, 0] = True
            safe_prior_embeddings[no_prior, 0] = 0.0
        prior_context, _ = self.prior_cross_attention(
            query=evidence_summary.unsqueeze(1),
            key=safe_prior_embeddings,
            value=safe_prior_embeddings,
            key_padding_mask=~safe_prior_mask,
        )
        prior_context = prior_context.squeeze(1)
        return torch.where(no_prior.unsqueeze(1), torch.zeros_like(prior_context), prior_context)

    def forward(
        self,
        sentence_input_ids: torch.Tensor,
        sentence_attention_mask: torch.Tensor,
        pair_input_ids: torch.Tensor,
        pair_attention_mask: torch.Tensor,
        sentence_counts: torch.Tensor,
        valid_sentence_mask: torch.Tensor,
        prior_input_ids: torch.Tensor,
        prior_attention_mask: torch.Tensor,
        prior_counts: torch.Tensor,
        valid_prior_mask: torch.Tensor,
        relation_labels: torch.Tensor | None = None,
        relation_group_labels: torch.Tensor | None = None,
        novelty_labels: torch.Tensor | None = None,
        evidence_targets: torch.Tensor | None = None,
        consistency_labels: torch.Tensor | None = None,
        evidence_mask_override: torch.Tensor | None = None,
        **_: Any,
    ) -> ForwardOutput:
        batch_size, max_sentences = valid_sentence_mask.shape
        sentence_embeddings = self._build_sentence_embeddings(
            sentence_input_ids=sentence_input_ids,
            sentence_attention_mask=sentence_attention_mask,
            sentence_counts=sentence_counts,
            max_sentences=max_sentences,
        )
        pair_embedding = self._build_pair_embedding(
            pair_input_ids=pair_input_ids,
            pair_attention_mask=pair_attention_mask,
        )
        evidence_logits = self._compute_evidence_logits(
            sentence_embeddings=sentence_embeddings,
            pair_embedding=pair_embedding,
            valid_sentence_mask=valid_sentence_mask,
        )
        evidence_summary = self._compute_evidence_summary(
            sentence_embeddings=sentence_embeddings,
            evidence_logits=evidence_logits,
            valid_sentence_mask=valid_sentence_mask,
            evidence_mask_override=evidence_mask_override,
        )
        prior_embeddings = self._build_prior_embeddings(
            prior_input_ids=prior_input_ids,
            prior_attention_mask=prior_attention_mask,
            prior_counts=prior_counts,
            max_prior_snippets=valid_prior_mask.size(1),
        )
        prior_summary = self._pool_priors(
            prior_embeddings=prior_embeddings,
            pair_embedding=pair_embedding,
            valid_prior_mask=valid_prior_mask,
        )
        prior_context = self._attend_prior_context(
            evidence_summary=evidence_summary,
            prior_embeddings=prior_embeddings,
            valid_prior_mask=valid_prior_mask,
        )
        fused = torch.cat(
            [
                evidence_summary,
                pair_embedding,
                prior_summary,
                prior_context,
                torch.abs(evidence_summary - prior_summary),
                evidence_summary * prior_summary,
            ],
            dim=-1,
        )
        fused = self.dropout(fused)
        relation_logits = self.relation_head(fused)
        novelty_logits = self.novelty_head(fused) if self.novelty_head is not None else None
        consistency_logits = self.consistency_head(fused)

        loss = None
        if relation_labels is not None:
            relation_loss = F.cross_entropy(
                relation_logits,
                relation_labels,
                weight=self.relation_class_weights,
            )
            loss = self.relation_loss_weight * relation_loss
            if (
                self.relation_group_head is not None
                and relation_group_labels is not None
                and self.relation_group_loss_weight > 0.0
            ):
                relation_group_logits = self.relation_group_head(fused)
                relation_group_loss = F.cross_entropy(relation_group_logits, relation_group_labels)
                loss = loss + (self.relation_group_loss_weight * relation_group_loss)
            if evidence_targets is not None:
                evidence_loss = F.binary_cross_entropy_with_logits(
                    evidence_logits[valid_sentence_mask],
                    evidence_targets[valid_sentence_mask],
                )
                loss = loss + (self.evidence_loss_weight * evidence_loss)
            if novelty_logits is not None and novelty_labels is not None and (novelty_labels != -100).any():
                valid = novelty_labels != -100
                novelty_loss = F.cross_entropy(
                    novelty_logits[valid],
                    novelty_labels[valid],
                    weight=self.novelty_class_weights,
                )
                loss = loss + (self.novelty_loss_weight * novelty_loss)
            if consistency_labels is not None and self.consistency_loss_weight > 0.0:
                valid_consistency = consistency_labels != -100
                if valid_consistency.any():
                    consistency_loss = F.cross_entropy(
                        consistency_logits[valid_consistency],
                        consistency_labels[valid_consistency],
                    )
                    loss = loss + (self.consistency_loss_weight * consistency_loss)

        return ForwardOutput(
            loss=loss,
            relation_logits=relation_logits,
            novelty_logits=novelty_logits,
            evidence_logits=evidence_logits,
            consistency_logits=consistency_logits,
        )


def load_encoder(
    encoder_name: str,
    hidden_size: int,
    tokenizer,
    local_files_only: bool = False,
    allow_simple_fallback: bool = True,
):
    if isinstance(tokenizer, SimpleTokenizer) or encoder_name == "local-hash-encoder":
        return SimpleEncoder(vocab_size=tokenizer.vocab_size, hidden_size=hidden_size)
    try:
        return AutoModel.from_pretrained(encoder_name, local_files_only=local_files_only)
    except OSError:
        if not allow_simple_fallback:
            raise
        return SimpleEncoder(vocab_size=tokenizer.vocab_size, hidden_size=hidden_size)
