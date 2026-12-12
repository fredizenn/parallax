"""Parse every registry JSON once and report failures."""
import sys
from pathlib import Path

from parallax.parsers.ctgov import load_ctgov

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/ctgov")
files = sorted(folder.glob("*.json"))
failed = 0
for p in files:
    try:
        load_ctgov(p)
    except Exception as e:
        failed += 1
        print(f"{p.name}: {type(e).__name__}: {e}")
print(f"{len(files) - failed}/{len(files)} parsed")