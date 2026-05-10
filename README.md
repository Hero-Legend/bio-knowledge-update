# Bio Knowledge Update

Code release for experiments on evidence-grounded biomedical relation extraction and knowledge update behavior.

This public package intentionally contains code, configuration templates, and data-conversion utilities only. It does not include manuscript files, raw biomedical datasets, processed datasets, model checkpoints, API outputs, or paper result artifacts.

## Repository Contents

- `src/bio_kup/`: Python package for dataset loading, training, evaluation, LLM baselines, calibration, and analysis utilities.
- `configs/`: example experiment configurations.
- `configs/datasets/`: dataset-specific configuration templates.
- `scripts/`: helper scripts for toy-data generation and conversion from externally obtained datasets.
- `DATA.md`: data policy, expected schema, and dataset preparation notes.
- `PUBLICATION_CHECKLIST.md`: pre-publication review checklist.

## Installation

Use Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Linux or macOS, activate the environment with:

```bash
source .venv/bin/activate
```

## Smoke Test With Synthetic Data

The repository includes a tiny synthetic toy-data generator so that the code can be tested without redistributing real biomedical datasets.

```bash
python scripts/make_toy_data.py
python -m bio_kup.cli.inspect_dataset --dataset biored --dataset-root data --split train
```

The generated `data/` directory is ignored by Git and should not be committed.

## Real Datasets

Real benchmark data is not included. Download each dataset from its official provider and follow the relevant license, terms of use, and citation requirements.

Supported dataset loaders and conversion scripts cover BioRED, CDR, ChemProt, DDI2013, and GDA-style normalized inputs. See `DATA.md` for the expected JSONL schema.

## Running Experiments

Example:

```bash
python -m bio_kup.cli.run_experiment --config configs/experiment_prior_guided_conflict_lite_toy.yaml
```

Large experiments may require GPU-enabled PyTorch and locally prepared datasets.

## API-Based Baselines

Some LLM baseline utilities read API credentials from environment variables. Do not write API keys into config files or commit local `.env` files.

Typical usage:

```bash
set OPENAI_API_KEY=...
python -m bio_kup.cli.run_api_biomedical_llm_batch --help
```

Use the equivalent `export OPENAI_API_KEY=...` form on Linux or macOS.

## What Is Excluded

The public release excludes:

- manuscript drafts and submission files
- raw and processed biomedical datasets
- experimental outputs and prediction files
- model checkpoints and cached model weights
- private notes, recovered conversation logs, local scripts, and machine-specific paths
- credentials, API keys, tokens, and remote server details

## License

License is currently TBD. Choose and add a license before making the GitHub repository public.

## Citation

Citation information will be added after the paper or preprint is publicly available.
