"""Download the 12 Ultralytics detector weights used in this study into models/weights/ and verify them against
models/weights/SHA256SUMS.txt (weights are not redistributed in this repository).
Usage: .venv/bin/python scripts/fetch_weights.py
"""
import hashlib, sys
from pathlib import Path

from ultralytics.utils.downloads import attempt_download_asset

W = Path("models/weights"); W.mkdir(parents=True, exist_ok=True)
sums = dict(reversed(l.split()) for l in (W / "SHA256SUMS.txt").read_text().splitlines() if l.strip())
bad = []
for name, digest in sorted(sums.items()):
    p = W / name
    if not p.exists():
        attempt_download_asset(str(p))
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print(f"{name}: {'OK' if h == digest else 'MISMATCH'}"); bad += [name] if h != digest else []
sys.exit(1 if bad else 0)
