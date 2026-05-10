from __future__ import annotations

from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_root = project_root / "raw_data"
    normalized_root = project_root / "data"
    expected = {
        "biored": "Place official BioRED raw files here, for example the extracted train/dev/test PubTator-style files.",
        "ddi2013": "Place official DDIExtraction 2013 XML split folders here.",
        "chemprot": "Place official ChemProt TSV files or split folders here.",
    }
    for name, note in expected.items():
        raw_dir = raw_root / name
        raw_dir.mkdir(parents=True, exist_ok=True)
        normalized_dir = normalized_root / name
        normalized_dir.mkdir(parents=True, exist_ok=True)
        readme = raw_dir / "README.txt"
        if not readme.exists():
            readme.write_text(note + "\n", encoding="utf-8")
    print(f"Prepared raw data folders in {raw_root}")
    print(f"Prepared normalized data folders in {normalized_root}")


if __name__ == "__main__":
    main()
