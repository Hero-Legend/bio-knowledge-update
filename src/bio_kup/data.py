from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import re

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from bio_kup.schemas import DocumentExample, PairExample


def _is_sane_max_length(value: Any) -> bool:
    return isinstance(value, int) and 0 < value <= 4096


def _config_max_position_embeddings(tokenizer: AutoTokenizer) -> int | None:
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if not name_or_path:
        return None
    config_path = Path(str(name_or_path)) / "config.json"
    if not config_path.exists():
        return None
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    value = raw.get("max_position_embeddings")
    return int(value) if _is_sane_max_length(value) else None


def resolve_tokenizer_max_length(tokenizer: AutoTokenizer, requested_max_length: int) -> int:
    candidates: list[int] = []

    model_max_length = getattr(tokenizer, "model_max_length", None)
    if _is_sane_max_length(model_max_length):
        candidates.append(int(model_max_length))

    init_kwargs = getattr(tokenizer, "init_kwargs", {})
    init_model_max = init_kwargs.get("model_max_length") if isinstance(init_kwargs, dict) else None
    if _is_sane_max_length(init_model_max):
        candidates.append(int(init_model_max))

    max_model_input_sizes = getattr(tokenizer, "max_model_input_sizes", None)
    if _is_sane_max_length(max_model_input_sizes):
        candidates.append(int(max_model_input_sizes))
    elif isinstance(max_model_input_sizes, dict):
        candidates.extend(int(value) for value in max_model_input_sizes.values() if _is_sane_max_length(value))

    config_max_length = _config_max_position_embeddings(tokenizer)
    if config_max_length is not None:
        candidates.append(config_max_length)

    if candidates:
        return min(requested_max_length, min(candidates))
    return requested_max_length


def flatten_documents(documents: list[DocumentExample]) -> list[PairExample]:
    pair_examples: list[PairExample] = []
    for document in documents:
        entity_by_id = {}
        for entity in document.entities:
            entity_by_id[entity.entity_id] = entity
            for alias in entity.entity_id.replace("|", ",").split(","):
                alias = alias.strip()
                if alias:
                    entity_by_id[alias] = entity
        for index, pair in enumerate(document.candidate_pairs):
            head = entity_by_id[pair.head_id]
            tail = entity_by_id[pair.tail_id]
            pair_examples.append(
                PairExample(
                    document_id=document.document_id,
                    pair_id=f"{document.document_id}:{index}",
                    dataset_name=document.dataset_name,
                    document_text=document.document_text,
                    sentences=document.sentences,
                    head_id=pair.head_id,
                    tail_id=pair.tail_id,
                    head_text=head.text,
                    tail_text=tail.text,
                    head_type=head.entity_type,
                    tail_type=tail.entity_type,
                    relation_label=pair.relation_label,
                    evidence_sentence_ids=pair.evidence_sentence_ids,
                    novelty_label=pair.novelty_label,
                    prior_snippets=pair.prior_snippets,
                    consistency_label=pair.consistency_label,
                )
            )
    return pair_examples


def build_prompt_prefix(example: PairExample) -> str:
    return (
        f"Head entity: {example.head_text} ({example.head_type}). "
        f"Tail entity: {example.tail_text} ({example.tail_type}). "
    )


def build_document_text(example: PairExample) -> str:
    return build_prompt_prefix(example) + "Document: " + example.document_text


def build_sentence_text(example: PairExample, sentence: str, sentence_index: int) -> str:
    return build_prompt_prefix(example) + f"Sentence {sentence_index}: {sentence}"


def _contains_mention(sentence: str, mention: str) -> bool:
    if not mention:
        return False
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(mention)}(?![A-Za-z0-9])", sentence, flags=re.IGNORECASE) is not None


def build_sentence_graph(example: PairExample, max_sentences: int) -> list[list[float]]:
    clipped_sentences = example.sentences[:max_sentences]
    graph = [[0.0 for _ in range(max_sentences)] for _ in range(max_sentences)]
    for idx in range(len(clipped_sentences)):
        graph[idx][idx] = 1.0
        if idx > 0:
            graph[idx][idx - 1] = 1.0
            graph[idx - 1][idx] = 1.0
        if idx != 0:
            graph[0][idx] = 1.0
            graph[idx][0] = 1.0

    head_sentences = [
        idx for idx, sentence in enumerate(clipped_sentences) if _contains_mention(sentence, example.head_text)
    ]
    tail_sentences = [
        idx for idx, sentence in enumerate(clipped_sentences) if _contains_mention(sentence, example.tail_text)
    ]
    for left in head_sentences:
        for right in head_sentences:
            graph[left][right] = 1.0
    for left in tail_sentences:
        for right in tail_sentences:
            graph[left][right] = 1.0
    for left in head_sentences:
        for right in tail_sentences:
            if abs(left - right) <= 2:
                graph[left][right] = 1.0
                graph[right][left] = 1.0
    return graph


@dataclass
class LabelVocab:
    relation_to_id: dict[str, int]
    novelty_to_id: dict[str, int]
    relation_group_to_id: dict[str, int]

    @classmethod
    def from_config(cls, relation_labels: list[str], novelty_labels: list[str]) -> "LabelVocab":
        relation_groups = []
        for label in relation_labels:
            group = cls.relation_group_name(label)
            if group not in relation_groups:
                relation_groups.append(group)
        return cls(
            relation_to_id={label: idx for idx, label in enumerate(relation_labels)},
            novelty_to_id={label: idx for idx, label in enumerate(novelty_labels)},
            relation_group_to_id={label: idx for idx, label in enumerate(relation_groups)},
        )

    @staticmethod
    def relation_group_name(label: str) -> str:
        lowered = label.lower()
        if lowered in {"none", "no_relation", "no-relation"}:
            return "none"
        if label == "Association":
            return "association"
        if label == "Positive_Correlation":
            return "positive"
        if label == "Negative_Correlation":
            return "negative"
        return "other"

    def relation_id(self, label: str) -> int:
        return self.relation_to_id[label]

    def novelty_id(self, label: str | None) -> int:
        if label is None:
            return -100
        return self.novelty_to_id[label]

    def relation_group_id(self, label: str) -> int:
        return self.relation_group_to_id[self.relation_group_name(label)]


class PairDataset(Dataset):
    def __init__(self, pairs: list[PairExample]) -> None:
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> PairExample:
        return self.pairs[index]


class BaselineCollator:
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        label_vocab: LabelVocab,
        max_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.label_vocab = label_vocab
        self.max_length = resolve_tokenizer_max_length(tokenizer, max_length)

    def __call__(self, batch: list[PairExample]) -> dict[str, Any]:
        texts = [build_document_text(example) for example in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["relation_labels"] = torch.tensor(
            [self.label_vocab.relation_id(example.relation_label) for example in batch],
            dtype=torch.long,
        )
        encoded["relation_group_labels"] = torch.tensor(
            [self.label_vocab.relation_group_id(example.relation_label) for example in batch],
            dtype=torch.long,
        )
        encoded["novelty_labels"] = torch.tensor(
            [self.label_vocab.novelty_id(example.novelty_label) for example in batch],
            dtype=torch.long,
        )
        encoded["pair_examples"] = batch
        return encoded


class EvidenceFirstCollator:
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        label_vocab: LabelVocab,
        max_sentence_length: int,
        max_sentences: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.label_vocab = label_vocab
        self.max_sentence_length = resolve_tokenizer_max_length(tokenizer, max_sentence_length)
        self.max_sentences = max_sentences

    def __call__(self, batch: list[PairExample]) -> dict[str, Any]:
        sentence_texts: list[str] = []
        sentence_counts: list[int] = []
        evidence_targets = []
        valid_masks = []
        sentence_graphs = []
        pair_texts = []

        for example in batch:
            clipped_sentences = example.sentences[: self.max_sentences]
            sentence_counts.append(len(clipped_sentences))
            pair_texts.append(build_prompt_prefix(example))
            sentence_texts.extend(
                build_sentence_text(example, sentence, idx) for idx, sentence in enumerate(clipped_sentences)
            )
            target = [0.0] * self.max_sentences
            mask = [0] * self.max_sentences
            for idx in range(len(clipped_sentences)):
                mask[idx] = 1
            for idx in example.evidence_sentence_ids:
                if 0 <= idx < self.max_sentences:
                    target[idx] = 1.0
            evidence_targets.append(target)
            valid_masks.append(mask)
            sentence_graphs.append(build_sentence_graph(example, self.max_sentences))

        sentence_encoded = self.tokenizer(
            sentence_texts if sentence_texts else [""],
            padding=True,
            truncation=True,
            max_length=self.max_sentence_length,
            return_tensors="pt",
        )
        pair_encoded = self.tokenizer(
            pair_texts,
            padding=True,
            truncation=True,
            max_length=min(self.max_sentence_length, 128),
            return_tensors="pt",
        )
        return {
            "sentence_input_ids": sentence_encoded["input_ids"],
            "sentence_attention_mask": sentence_encoded["attention_mask"],
            "pair_input_ids": pair_encoded["input_ids"],
            "pair_attention_mask": pair_encoded["attention_mask"],
            "sentence_counts": torch.tensor(sentence_counts, dtype=torch.long),
            "evidence_targets": torch.tensor(evidence_targets, dtype=torch.float),
            "valid_sentence_mask": torch.tensor(valid_masks, dtype=torch.bool),
            "sentence_graph": torch.tensor(sentence_graphs, dtype=torch.float),
            "relation_labels": torch.tensor(
                [self.label_vocab.relation_id(example.relation_label) for example in batch],
                dtype=torch.long,
            ),
            "relation_group_labels": torch.tensor(
                [self.label_vocab.relation_group_id(example.relation_label) for example in batch],
                dtype=torch.long,
            ),
            "novelty_labels": torch.tensor(
                [self.label_vocab.novelty_id(example.novelty_label) for example in batch],
                dtype=torch.long,
            ),
            "pair_examples": batch,
        }


def build_prior_text(example: PairExample, prior_text: str, prior_title: str | None = None) -> str:
    title = f" Title: {prior_title}." if prior_title else ""
    return build_prompt_prefix(example) + f"Prior evidence:{title} {prior_text}"


class PriorEvidenceCollator(EvidenceFirstCollator):
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        label_vocab: LabelVocab,
        max_sentence_length: int,
        max_sentences: int,
        max_prior_tokens: int,
        max_prior_snippets: int,
        random_prior_control: bool = False,
    ) -> None:
        super().__init__(
            tokenizer=tokenizer,
            label_vocab=label_vocab,
            max_sentence_length=max_sentence_length,
            max_sentences=max_sentences,
        )
        self.max_prior_tokens = resolve_tokenizer_max_length(tokenizer, max_prior_tokens)
        self.max_prior_snippets = max(1, max_prior_snippets)
        self.random_prior_control = random_prior_control
        self.consistency_to_id = {"consistent": 0, "conflicting": 1}

    def __call__(self, batch: list[PairExample]) -> dict[str, Any]:
        encoded = super().__call__(batch)
        prior_texts: list[str] = []
        prior_counts: list[int] = []
        valid_prior_masks = []
        consistency_labels = []
        prior_batches = [example.prior_snippets[: self.max_prior_snippets] for example in batch]
        if self.random_prior_control and len(prior_batches) > 1:
            prior_batches = prior_batches[1:] + prior_batches[:1]

        for example, snippets in zip(batch, prior_batches, strict=False):
            prior_counts.append(len(snippets))
            valid_mask = [0] * self.max_prior_snippets
            for idx, snippet in enumerate(snippets):
                valid_mask[idx] = 1
                prior_texts.append(
                    build_prior_text(
                        example=example,
                        prior_text=snippet.prior_text,
                        prior_title=snippet.prior_title,
                    )
                )
            valid_prior_masks.append(valid_mask)
            consistency_labels.append(self.consistency_to_id.get(str(example.consistency_label), -100))

        prior_encoded = self.tokenizer(
            prior_texts if prior_texts else [""],
            padding=True,
            truncation=True,
            max_length=self.max_prior_tokens,
            return_tensors="pt",
        )
        encoded["prior_input_ids"] = prior_encoded["input_ids"]
        encoded["prior_attention_mask"] = prior_encoded["attention_mask"]
        encoded["prior_counts"] = torch.tensor(prior_counts, dtype=torch.long)
        encoded["valid_prior_mask"] = torch.tensor(valid_prior_masks, dtype=torch.bool)
        encoded["consistency_labels"] = torch.tensor(consistency_labels, dtype=torch.long)
        return encoded


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved
