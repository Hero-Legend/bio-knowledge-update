# Data Policy and Schema

This repository does not redistribute real biomedical datasets. Users must obtain all datasets from their official sources and comply with the corresponding licenses and terms.

## Included Data

No real data files are included.

The script below creates a tiny synthetic dataset for local smoke testing only:

```bash
python scripts/make_toy_data.py
```

It writes files under `data/`, which is ignored by Git.

## Expected Layout

Place locally prepared datasets under:

```text
data/
  biored/
    train.jsonl
    dev.jsonl
    test.jsonl
  chemprot/
    train.jsonl
    dev.jsonl
    test.jsonl
  ddi2013/
    train.jsonl
    dev.jsonl
    test.jsonl
```

Other dataset loaders may use the same normalized JSONL format.

## Normalized JSONL Record

Each line is one document-level record:

```json
{
  "document_id": "example-1",
  "document_text": "DrugA inhibits ProteinB in vitro.",
  "sentences": ["DrugA inhibits ProteinB in vitro."],
  "entities": [
    {"id": "E1", "text": "DrugA", "type": "Chemical", "start": 0, "end": 5},
    {"id": "E2", "text": "ProteinB", "type": "Gene", "start": 15, "end": 23}
  ],
  "candidate_pairs": [
    {
      "head_id": "E1",
      "tail_id": "E2",
      "relation_label": "Association",
      "evidence_sentence_ids": [0],
      "novelty_label": "novel",
      "prior_snippets": [
        {
          "prior_pmid": "prior-example-1",
          "prior_year": 2010,
          "prior_title": "Prior evidence",
          "prior_text": "DrugA was previously associated with ProteinB regulation.",
          "source_type": "primary_article",
          "retrieval_score": 1.0
        }
      ],
      "consistency_label": "consistent"
    }
  ]
}
```

Fields such as `novelty_label`, `prior_snippets`, and `consistency_label` may be absent or null when they are not available for a dataset or experiment.

## Conversion Utilities

The `scripts/` directory contains converters for common biomedical relation extraction datasets. These scripts are provided to help transform locally obtained source data into the normalized JSONL format.

Do not commit converted outputs unless they are synthetic examples that are explicitly safe to redistribute.
