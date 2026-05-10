from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clone a YAML config with lightweight overrides.")
    parser.add_argument("--base-config", required=True, help="Path to the source YAML config.")
    parser.add_argument("--output-config", required=True, help="Path to the cloned YAML config.")
    parser.add_argument("--seed", type=int, help="Optional experiment seed override.")
    parser.add_argument("--experiment-name", help="Optional experiment name override.")
    parser.add_argument("--output-dir", help="Optional output directory override.")
    parser.add_argument(
        "--set-llm-enabled",
        choices=("true", "false"),
        help="Optional override for llm_baselines.enabled.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = Path(args.base_config)
    output_config = Path(args.output_config)

    with base_config.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    raw.setdefault("experiment", {})
    if args.seed is not None:
        raw["experiment"]["seed"] = int(args.seed)
    if args.experiment_name:
        raw["experiment"]["name"] = args.experiment_name
    if args.output_dir:
        raw["experiment"]["output_dir"] = args.output_dir

    if args.set_llm_enabled is not None:
        raw.setdefault("llm_baselines", {})
        raw["llm_baselines"]["enabled"] = args.set_llm_enabled == "true"

    output_config.parent.mkdir(parents=True, exist_ok=True)
    with output_config.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(raw, handle, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    main()
