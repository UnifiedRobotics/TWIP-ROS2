# SPDX-License-Identifier: BSD-3-Clause

"""Loads the isaacsim launch scripts' YAML config: a single nested mapping, grouped by
subsystem (robot, lidar, imu, joint_commands, ...).

No isaacsim/carb imports here, so this is safe to import before a SimulationApp exists.
"""

from pathlib import Path

import yaml


def load_config(path: str | Path, *, root_key: str = "isaacsim") -> dict:
    """Load a YAML config file and return the mapping under root_key.

    Raises FileNotFoundError if the file is missing, and KeyError if root_key is absent.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open() as f:
        data = yaml.safe_load(f) or {}

    if root_key not in data:
        raise KeyError(f"'{root_key}' key not found in {path}")

    return data[root_key]
