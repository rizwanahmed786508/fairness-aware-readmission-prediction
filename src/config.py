from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def load_config(path=None):
    return yaml.safe_load(Path(path or ROOT / "configs/experiment.yaml").read_text())
