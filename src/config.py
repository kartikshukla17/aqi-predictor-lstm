from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config.yaml") -> dict:
    cfg_path = ROOT / path if not Path(path).is_absolute() else Path(path)
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def resolve(rel: str) -> Path:
    return ROOT / rel
