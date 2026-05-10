from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Entity:
    entity_id: str
    text: str
    entity_type: str
    start: int
    end: int


@dataclass(slots=True)
class CandidatePair:
    head_id: str
    tail_id: str
    relation_label: str
    evidence_sentence_ids: list[int] = field(default_factory=list)
    novelty_label: str | None = None
    prior_snippets: list["PriorSnippet"] = field(default_factory=list)
    consistency_label: str | None = None


@dataclass(slots=True)
class PriorSnippet:
    prior_pmid: str
    prior_year: int | None
    prior_title: str | None
    prior_text: str
    source_type: str | None = None
    retrieval_score: float | None = None


@dataclass(slots=True)
class DocumentExample:
    document_id: str
    document_text: str
    sentences: list[str]
    entities: list[Entity]
    candidate_pairs: list[CandidatePair]
    dataset_name: str


@dataclass(slots=True)
class PairExample:
    document_id: str
    pair_id: str
    dataset_name: str
    document_text: str
    sentences: list[str]
    head_id: str
    tail_id: str
    head_text: str
    tail_text: str
    head_type: str
    tail_type: str
    relation_label: str
    evidence_sentence_ids: list[int] = field(default_factory=list)
    novelty_label: str | None = None
    prior_snippets: list[PriorSnippet] = field(default_factory=list)
    consistency_label: str | None = None


@dataclass(slots=True)
class ModelOutput:
    relation_label: str
    evidence_sentence_ids: list[int]
    novelty_label: str | None
    relation_scores: dict[str, float] = field(default_factory=dict)
    evidence_scores: dict[int, float] = field(default_factory=dict)
    novelty_scores: dict[str, float] = field(default_factory=dict)
    consistency_label: str | None = None
    consistency_scores: dict[str, float] = field(default_factory=dict)
