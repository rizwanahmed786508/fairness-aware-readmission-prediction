"""Fetch UCI dataset id=296. If the network blocks it, download by hand into data/raw/."""
import hashlib
from src.config import ROOT, load_config

def main():
    out = ROOT / load_config()["raw_path"]
    if not out.exists():
        from ucimlrepo import fetch_ucirepo
        out.parent.mkdir(parents=True, exist_ok=True)
        fetch_ucirepo(id=296).data.original.to_csv(out, index=False)
    print(out, "sha256:", hashlib.sha256(out.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
