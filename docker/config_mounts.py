"""List the host directories referenced by ``configs/user_configs.yaml``.

Used by ``launching_container.sh`` to auto-mount datasets and output directories that live
outside the repository. It runs inside the PrecisionTrack image (so the host needs neither
Python nor PyYAML), with the repository mounted at its *host* path, which makes the paths
printed here valid host paths.

Output: one ``<kind>\t<section.key>\t<absolute path>`` line per path, where ``kind`` is
``input`` (a directory that should already exist), ``output`` (a directory the tools write to)
or ``file`` (a file whose parent directory must be mounted).
"""

import importlib.util
import os
import sys

import yaml

# (section, key, kind)
PATH_FIELDS = (
    ("general", "metainfo", "file"),
    ("training", "data_root", "input"),
    ("training", "training_checkpoint", "file"),
    ("training", "deploying_directory", "output"),
    ("tracking", "saving_directory", "output"),
    ("tracking", "mot_data_root", "input"),
    ("action_recognition", "action_recognition_data_root", "input"),
    ("validation", "validation_configuration_file", "file"),
)


def load_paths_module(repo_root):
    """Load ``precision_track/utils/paths.py`` alone, without importing the (heavy) package."""
    path = os.path.join(repo_root, "precision_track", "utils", "paths.py")
    spec = importlib.util.spec_from_file_location("_pt_paths", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    repo_root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = load_paths_module(repo_root)

    with open(paths.USER_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    for section, key, kind in PATH_FIELDS:
        value = (cfg.get(section) or {}).get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        print(f"{kind}\t{section}.{key}\t{paths.resolve_from_tools(value.strip())}")


if __name__ == "__main__":
    main()
