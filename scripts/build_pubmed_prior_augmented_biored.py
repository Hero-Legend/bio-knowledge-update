from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


@dataclass(slots=True)
class PubMedRecord:
    pmid: str
    year: int | None
    title: str
    abstract: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a small prior-augmented BioRED dataset from PubMed.")
    parser.add_argument("--input-root", required=True, help="Input BioRED root containing train/dev/test JSONL files.")
    parser.add_argument("--output-root", required=True, help="Output root for prior-augmented BioRED JSONL files.")
    parser.add_argument("--splits", nargs="+", default=["train", "dev"], help="Splits to augment.")
    parser.add_argument("--max-documents-per-split", type=int, default=0, help="0 means all documents.")
    parser.add_argument("--retmax", type=int, default=8, help="PubMed records to fetch per pair query.")
    parser.add_argument("--max-priors", type=int, default=3, help="Maximum prior snippets per pair.")
    parser.add_argument("--sleep", type=float, default=0.34, help="Sleep between NCBI requests.")
    parser.add_argument("--request-timeout", type=float, default=10.0, help="HTTP timeout per NCBI request.")
    parser.add_argument("--max-pairs-per-split", type=int, default=0, help="0 means all candidate pairs.")
    parser.add_argument(
        "--smoke-friendly-only",
        action="store_true",
        help="Keep only easier-to-retrieve pairs for smoke experiments.",
    )
    parser.add_argument("--email", default="", help="Optional email parameter for NCBI E-utilities.")
    parser.add_argument("--cache-path", default="", help="Optional JSON cache path.")
    parser.add_argument("--allow-current-or-newer", action="store_true", help="Disable time filtering.")
    return parser.parse_args()


def request_text(url: str, sleep_seconds: float, timeout: float) -> str:
    time.sleep(max(0.0, sleep_seconds))
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def eutils_url(endpoint: str, params: dict[str, str | int]) -> str:
    return f"{EUTILS}/{endpoint}?{urllib.parse.urlencode(params)}"


def normalize_aliases(text: str) -> list[str]:
    raw = re.sub(r"\s+", " ", text).strip()
    if not raw:
        return []
    aliases = {raw}
    aliases.add(raw.replace("-", " "))
    aliases.add(raw.replace("'", ""))
    aliases.add(re.sub(r"\([^)]*\)", "", raw).strip())
    aliases.add(re.sub(r"[^A-Za-z0-9\s-]", " ", raw).strip())
    tokens = [token for token in re.split(r"[\s/-]+", raw) if token]
    alpha_tokens = [token for token in tokens if re.search(r"[A-Za-z]", token)]
    if alpha_tokens:
        aliases.add(" ".join(alpha_tokens[:4]).strip())
    cleaned = []
    for alias in aliases:
        alias = re.sub(r"\s+", " ", alias).strip()
        if len(alias) >= 3 and re.search(r"[A-Za-z]", alias):
            cleaned.append(alias)
    # preserve order while deduplicating
    seen = set()
    ordered = []
    for alias in cleaned:
        lower = alias.lower()
        if lower not in seen:
            seen.add(lower)
            ordered.append(alias)
    return ordered[:5]


def build_query(head: str, tail: str) -> str:
    head_aliases = normalize_aliases(head)
    tail_aliases = normalize_aliases(tail)
    head_expr = " OR ".join(f'"{alias}"[Title/Abstract]' for alias in head_aliases) or f'"{head}"[Title/Abstract]'
    tail_expr = " OR ".join(f'"{alias}"[Title/Abstract]' for alias in tail_aliases) or f'"{tail}"[Title/Abstract]'
    return f"({head_expr}) AND ({tail_expr})"


def search_pmids(head: str, tail: str, retmax: int, email: str, sleep_seconds: float, timeout: float) -> list[str]:
    query = build_query(head, tail)
    params: dict[str, str | int] = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": retmax,
        "sort": "relevance",
    }
    if email:
        params["email"] = email
    raw = request_text(eutils_url("esearch.fcgi", params), sleep_seconds, timeout)
    data = json.loads(raw)
    return [str(pmid) for pmid in data.get("esearchresult", {}).get("idlist", [])]


def text_of(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join(part.strip() for part in element.itertext() if part and part.strip())


def extract_year(article: ET.Element) -> int | None:
    for tag in (".//ArticleDate/Year", ".//JournalIssue/PubDate/Year", ".//PubMedPubDate/Year"):
        value = article.findtext(tag)
        if value and value.isdigit():
            return int(value)
    medline = article.findtext(".//JournalIssue/PubDate/MedlineDate")
    if medline:
        match = re.search(r"(19|20)\d{2}", medline)
        if match:
            return int(match.group(0))
    return None


def fetch_records(pmids: list[str], email: str, sleep_seconds: float, timeout: float) -> list[PubMedRecord]:
    if not pmids:
        return []
    params: dict[str, str | int] = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
    }
    if email:
        params["email"] = email
    raw = request_text(eutils_url("efetch.fcgi", params), sleep_seconds, timeout)
    root = ET.fromstring(raw)
    records: list[PubMedRecord] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//PMID") or ""
        title = text_of(article.find(".//ArticleTitle"))
        abstract_parts = [text_of(node) for node in article.findall(".//Abstract/AbstractText")]
        abstract = " ".join(part for part in abstract_parts if part)
        records.append(PubMedRecord(pmid=pmid, year=extract_year(article), title=title, abstract=abstract))
    return records


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def contains_entity(sentence: str, entity: str) -> bool:
    if not entity:
        return False
    return entity.lower() in sentence.lower()


POSITIVE_CUES = {
    "increase",
    "increased",
    "increases",
    "upregulate",
    "upregulated",
    "activate",
    "activated",
    "promote",
    "promoted",
    "positive",
}
NEGATIVE_CUES = {
    "decrease",
    "decreased",
    "decreases",
    "downregulate",
    "downregulated",
    "inhibit",
    "inhibited",
    "suppress",
    "suppressed",
    "negative",
}
NO_RELATION_CUES = {"no association", "not associated", "no significant", "no effect", "failed to"}
RELATION_CUES = POSITIVE_CUES | NEGATIVE_CUES | {"associated", "association", "bind", "binding", "interact", "interaction"}


def weak_consistency_label(relation_label: str, snippets: list[dict[str, Any]]) -> str | None:
    if not snippets:
        return None
    text = " ".join(str(snippet.get("prior_text", "")).lower() for snippet in snippets)
    relation = relation_label.lower()
    has_positive = any(cue in text for cue in POSITIVE_CUES)
    has_negative = any(cue in text for cue in NEGATIVE_CUES)
    has_no_relation = any(cue in text for cue in NO_RELATION_CUES)
    if relation == "positive_correlation":
        if has_negative or has_no_relation:
            return "conflicting"
        if has_positive or snippets:
            return "consistent"
    if relation == "negative_correlation":
        if has_positive or has_no_relation:
            return "conflicting"
        if has_negative or snippets:
            return "consistent"
    if relation in {"association", "bind", "drug_interaction", "cotreatment", "comparison", "conversion"}:
        if has_no_relation:
            return "conflicting"
        if any(cue in text for cue in RELATION_CUES) or snippets:
            return "consistent"
    return None


def snippet_score(sentence: str, title: str, head: str, tail: str) -> float:
    lowered = sentence.lower()
    score = 0.0
    score += 2.0 if contains_entity(sentence, head) else 0.0
    score += 2.0 if contains_entity(sentence, tail) else 0.0
    score += sum(0.5 for cue in RELATION_CUES if cue in lowered)
    score += 0.5 if contains_entity(title, head) else 0.0
    score += 0.5 if contains_entity(title, tail) else 0.0
    token_count = len(sentence.split())
    if token_count < 8 or token_count > 80:
        score -= 1.0
    return score


def build_snippets(
    records: list[PubMedRecord],
    current_pmid: str,
    current_year: int | None,
    head: str,
    tail: str,
    max_priors: int,
    allow_current_or_newer: bool,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for record in records:
        if record.pmid == current_pmid:
            continue
        if (
            not allow_current_or_newer
            and current_year is not None
            and record.year is not None
            and record.year >= current_year
        ):
            continue
        sentences = split_sentences(record.abstract)
        record_candidates: list[dict[str, Any]] = []
        for sentence in sentences:
            if not (contains_entity(sentence, head) and contains_entity(sentence, tail)):
                continue
            score = snippet_score(sentence, record.title, head, tail)
            record_candidates.append(
                {
                    "prior_pmid": record.pmid,
                    "prior_year": record.year,
                    "prior_title": record.title,
                    "prior_text": sentence,
                    "source_type": "pubmed",
                    "retrieval_score": score,
                }
            )
        if not record_candidates and contains_entity(record.abstract, head) and contains_entity(record.abstract, tail):
            best_sentence = max(
                sentences,
                key=lambda sentence: snippet_score(sentence, record.title, head, tail),
                default="",
            )
            if best_sentence:
                record_candidates.append(
                    {
                        "prior_pmid": record.pmid,
                        "prior_year": record.year,
                        "prior_title": record.title,
                        "prior_text": best_sentence,
                        "source_type": "pubmed_abstract_fallback",
                        "retrieval_score": snippet_score(best_sentence, record.title, head, tail) - 0.5,
                    }
                )
        candidates.extend(record_candidates)
    candidates.sort(key=lambda item: float(item["retrieval_score"]), reverse=True)
    return candidates[:max_priors]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def entity_text_map(document: dict[str, Any]) -> dict[str, str]:
    mapping = {}
    for entity in document.get("entities", []):
        entity_id = str(entity.get("entity_id", entity.get("id")))
        mapping[entity_id] = str(entity.get("text", ""))
    return mapping


def entity_meta_map(document: dict[str, Any]) -> dict[str, tuple[str, str]]:
    mapping: dict[str, tuple[str, str]] = {}
    for entity in document.get("entities", []):
        entity_id = str(entity.get("entity_id", entity.get("id")))
        mapping[entity_id] = (
            str(entity.get("text", "")),
            str(entity.get("entity_type", entity.get("type", ""))),
        )
    return mapping


def is_smoke_friendly_text(text: str) -> bool:
    if not text:
        return False
    if len(text) > 40:
        return False
    if re.search(r"\d{3,}", text):
        return False
    if "|" in text:
        return False
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    if letters == 0:
        return False
    if digits > letters:
        return False
    return True


def is_smoke_friendly_pair(head_text: str, head_type: str, tail_text: str, tail_type: str) -> bool:
    disallowed = {"SequenceVariant"}
    if head_type in disallowed or tail_type in disallowed:
        return False
    return is_smoke_friendly_text(head_text) and is_smoke_friendly_text(tail_text)


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    cache_path = Path(args.cache_path) if args.cache_path else output_root / "pubmed_prior_cache.json"
    cache: dict[str, Any] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    stats = {"pairs": 0, "pairs_with_prior": 0, "consistent": 0, "conflicting": 0, "uncertain": 0}
    for split in args.splits:
        rows = load_jsonl(input_root / f"{split}.jsonl")
        if args.max_documents_per_split > 0:
            rows = rows[: args.max_documents_per_split]
        augmented_rows = []
        processed_pairs = 0
        for document in rows:
            current_pmid = str(document.get("document_id", ""))
            current_record = None
            if current_pmid:
                key = f"pmid:{current_pmid}"
                if key not in cache:
                    try:
                        cache[key] = [
                            asdict(record)
                            for record in fetch_records([current_pmid], args.email, args.sleep, args.request_timeout)
                        ]
                    except Exception as exc:  # noqa: BLE001 - keep data construction resilient.
                        print(f"[warn] current PMID fetch failed {current_pmid}: {exc}", flush=True)
                        cache[key] = []
                current_items = cache.get(key, [])
                current_record = PubMedRecord(**current_items[0]) if current_items else None
            current_year = current_record.year if current_record is not None else None
            entities = entity_text_map(document)
            entity_meta = entity_meta_map(document)
            kept_pairs = []
            for pair in document.get("candidate_pairs", []):
                if args.max_pairs_per_split > 0 and processed_pairs >= args.max_pairs_per_split:
                    continue
                head_id = str(pair.get("head_id"))
                tail_id = str(pair.get("tail_id"))
                head = entities.get(head_id, "")
                tail = entities.get(tail_id, "")
                head_text, head_type = entity_meta.get(head_id, ("", ""))
                tail_text, tail_type = entity_meta.get(tail_id, ("", ""))
                if args.smoke_friendly_only and not is_smoke_friendly_pair(head_text, head_type, tail_text, tail_type):
                    continue
                processed_pairs += 1
                stats["pairs"] += 1
                query_key = f"{head}|||{tail}"
                if query_key not in cache:
                    print(f"[{split}] pair {processed_pairs}: {head} <> {tail}", flush=True)
                    try:
                        pmids = search_pmids(
                            head,
                            tail,
                            args.retmax,
                            args.email,
                            args.sleep,
                            args.request_timeout,
                        )
                        cache[query_key] = [
                            asdict(record)
                            for record in fetch_records(pmids, args.email, args.sleep, args.request_timeout)
                        ]
                    except Exception as exc:  # noqa: BLE001 - keep data construction resilient.
                        print(f"[warn] prior fetch failed for {head} <> {tail}: {exc}", flush=True)
                        cache[query_key] = []
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                records = [PubMedRecord(**item) for item in cache.get(query_key, [])]
                snippets = build_snippets(
                    records=records,
                    current_pmid=current_pmid,
                    current_year=current_year,
                    head=head,
                    tail=tail,
                    max_priors=args.max_priors,
                    allow_current_or_newer=args.allow_current_or_newer,
                )
                pair["prior_snippets"] = snippets
                label = weak_consistency_label(str(pair.get("relation_label", "")), snippets)
                pair["consistency_label"] = label
                if snippets:
                    stats["pairs_with_prior"] += 1
                if label == "consistent":
                    stats["consistent"] += 1
                elif label == "conflicting":
                    stats["conflicting"] += 1
                else:
                    stats["uncertain"] += 1
                kept_pairs.append(pair)
            document["candidate_pairs"] = kept_pairs
            augmented_rows.append(document)
        write_jsonl(output_root / f"{split}.jsonl", augmented_rows)
    (output_root / "prior_augmentation_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
