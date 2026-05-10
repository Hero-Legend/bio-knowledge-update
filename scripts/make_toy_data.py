from __future__ import annotations

import json
from pathlib import Path


def example_document(document_id: str, dataset_name: str, novelty: bool = True) -> dict:
    is_conflicting = document_id.endswith("-2")
    return {
        "document_id": document_id,
        "document_text": (
            "DrugA inhibits ProteinB in vitro. "
            "The study reports a previously unrecognized interaction between DrugA and ProteinB."
        ),
        "sentences": [
            "DrugA inhibits ProteinB in vitro.",
            "The study reports a previously unrecognized interaction between DrugA and ProteinB.",
        ],
        "entities": [
            {"id": "E1", "text": "DrugA", "type": "Chemical", "start": 0, "end": 5},
            {"id": "E2", "text": "ProteinB", "type": "Gene", "start": 15, "end": 23},
        ],
        "candidate_pairs": [
            {
                "head_id": "E1",
                "tail_id": "E2",
                "relation_label": "Association",
                "evidence_sentence_ids": [0, 1],
                "novelty_label": ("novel" if novelty else "background") if dataset_name == "biored" else None,
                "prior_snippets": [
                    {
                        "prior_pmid": f"prior-{document_id}",
                        "prior_year": 2010,
                        "prior_title": "Prior evidence for DrugA and ProteinB",
                        "prior_text": (
                            "DrugA was reported to increase ProteinB expression."
                            if is_conflicting
                            else "DrugA was previously associated with ProteinB regulation."
                        ),
                        "source_type": "primary_article",
                        "retrieval_score": 1.0,
                    }
                ],
                "consistency_label": "conflicting" if is_conflicting else "consistent",
            }
        ],
    }


def write_split(root: Path, split: str, dataset_name: str) -> None:
    records = [
        example_document(f"{dataset_name}-{split}-1", dataset_name, novelty=True),
        example_document(f"{dataset_name}-{split}-2", dataset_name, novelty=False),
    ]
    if dataset_name != "biored":
        for record in records:
            for pair in record["candidate_pairs"]:
                pair["novelty_label"] = None
    path = root / f"{split}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_root = project_root / "data"
    for dataset_name in ("biored", "ddi2013", "chemprot"):
        dataset_root = data_root / dataset_name
        dataset_root.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            write_split(dataset_root, split, dataset_name)
    print(f"Toy data written to {data_root}")


if __name__ == "__main__":
    main()
