import shutil
import pytest
from src.config import ROOT, load_config
from src.models.train import run
from tests import synthetic

@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c.update(bootstrap_samples=200, shap_sample=50, min_group_size=30, min_group_positives=20)
    return c

@pytest.fixture(scope="session")
def project(tmp_path_factory, cfg):
    """Full pipeline on fake data in a temporary folder."""
    root = tmp_path_factory.mktemp("proj")
    (root / "data/raw").mkdir(parents=True)
    synthetic.make().to_csv(root / cfg["raw_path"], index=False)
    shutil.copytree(ROOT / "docs", root / "docs")
    run(cfg, root)
    return root
