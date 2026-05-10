from __future__ import annotations

from bio_kup.datasets.base import BaseDatasetAdapter
from bio_kup.schemas import DocumentExample


class BioREDAdapter(BaseDatasetAdapter):
    dataset_name = "biored"

    def load_split(self, split: str) -> list[DocumentExample]:
        path = self.root / f"{split}.jsonl"
        return [self._build_example(item) for item in self._load_jsonl(path)]
