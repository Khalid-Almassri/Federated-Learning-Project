"""Access to configs/model.yaml: the model settings fixed in section C for all FL runs."""
from pathlib import Path

import yaml

MODEL_YAML = Path(__file__).resolve().parents[1] / "configs" / "model.yaml"


def load(path: Path = MODEL_YAML) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def model_spec(name: str | None = None, path: Path = MODEL_YAML) -> tuple[list[str], dict]:
    """(features, training config) for a named model; defaults to the primary model."""
    cfg = load(path)
    m = cfg["models"][name or cfg["primary"]]
    return m["features"], m["train"]
