"""Read independent action/proprio widths for launchers without opening datasets."""
import argparse
from pathlib import Path

import yaml


def action_dimensions(dataset_config, dataset_group="verse_posttrain"):
    with Path(dataset_config).open() as stream:
        config = yaml.safe_load(stream)
    slots = config[dataset_group]["unified_action_args"]["slot_config"]
    action = slots["total_dim"]
    proprio = slots.get("proprio_dim", action)
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (action, proprio)):
        raise ValueError("total_dim and proprio_dim must be positive integers")
    return action, proprio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--dataset-group", default="verse_posttrain")
    args = parser.parse_args()
    print(*action_dimensions(args.dataset_config, args.dataset_group))


if __name__ == "__main__":
    main()
