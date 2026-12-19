"""Download the MNIST archive used in the paper and check its SHA-256 digest.

Usage (from this folder):  python download_mnist.py

The file is saved as code/mnist.pkl.gz. It is a pickle file, so it is loaded
only after its digest matches the one recorded in results/manifest.json.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = ("https://raw.githubusercontent.com/mnielsen/"
       "neural-networks-and-deep-learning/master/data/mnist.pkl.gz")
SHA256 = "f11bb9e41d6c1b6c124aa38fd605497bdcfe2ee08cf7c2bb5a41ab5d759e1416"
DEST = Path(__file__).with_name("mnist.pkl.gz")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if DEST.exists() and digest(DEST) == SHA256:
        print(f"{DEST.name} already present and verified.")
        return 0
    tmp = DEST.with_suffix(".part")
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, tmp)
    if digest(tmp) != SHA256:
        tmp.unlink()
        print("SHA-256 mismatch: the downloaded file was removed.", file=sys.stderr)
        return 1
    tmp.replace(DEST)
    print(f"Saved and verified {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
