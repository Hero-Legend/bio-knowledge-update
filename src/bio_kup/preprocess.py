from __future__ import annotations

import itertools
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from bio_kup.schemas import CandidatePair, DocumentExample, Entity


SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


def naive_sentence_split(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    return [segment.strip() for segment in SENTENCE_SPLIT_PATTERN.split(text) if segment.strip()]


def sentence_spans(sentences: list[str], separator: str = " ") -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for sentence in sentences:
        start = cursor
        end = start + len(sentence)
        spans.append((start, end))
        cursor = end + len(separator)
    return spans


def find_sentence_ids_for_span(
    start: int,
    end: int,
    spans: list[tuple[int, int]],
) -> list[int]:
    matched = []
    for index, (sent_start, sent_end) in enumerate(spans):
        if start < sent_end and end > sent_start:
            matched.append(index)
    return matched


def infer_pair_evidence_from_entities(
    head: Entity,
    tail: Entity,
    sentences: list[str],
) -> list[int]:
    spans = sentence_spans(sentences)
    head_sentences = set(find_sentence_ids_for_span(head.start, head.end, spans))
    tail_sentences = set(find_sentence_ids_for_span(tail.start, tail.end, spans))
    shared = sorted(head_sentences & tail_sentences)
    if shared:
        return shared
    union = sorted(head_sentences | tail_sentences)
    return union[:1]


def write_jsonl(path: str | Path, examples: Iterable[DocumentExample]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(asdict(example), ensure_ascii=False) + "\n")


def build_negative_pairs(
    entities: list[Entity],
    positive_pairs: list[CandidatePair],
    allow_cross_type: bool = True,
) -> list[CandidatePair]:
    positive_keys = {(pair.head_id, pair.tail_id) for pair in positive_pairs}
    negatives: list[CandidatePair] = []
    for head, tail in itertools.combinations(entities, 2):
        if not allow_cross_type and head.entity_type != tail.entity_type:
            continue
        pair_key = (head.entity_id, tail.entity_id)
        reverse_key = (tail.entity_id, head.entity_id)
        if pair_key in positive_keys or reverse_key in positive_keys:
            continue
        negatives.append(
            CandidatePair(
                head_id=head.entity_id,
                tail_id=tail.entity_id,
                relation_label="none",
                evidence_sentence_ids=infer_pair_evidence_from_entities(head, tail, []),
                novelty_label=None,
            )
        )
    return negatives
