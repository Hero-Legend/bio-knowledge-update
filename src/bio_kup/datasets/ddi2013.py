from __future__ import annotations

from bio_kup.datasets.base import BaseDatasetAdapter
from bio_kup.schemas import DocumentExample


class DDI2013Adapter(BaseDatasetAdapter):
    dataset_name = "ddi2013"

    def load_split(self, split: str) -> list[DocumentExample]:
        path = self.root / f"{split}.jsonl"
        return [self._build_example(item) for item in self._load_jsonl(path)]
