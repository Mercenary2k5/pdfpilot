"""CLI: python ingest.py path/to/file.pdf path/to/folder ..."""
import sys
from pathlib import Path

from pdfpilot.pipeline import PDFPilot

if __name__ == "__main__":
    pilot = PDFPilot()
    paths = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        paths += sorted(p.glob("**/*.pdf")) if p.is_dir() else [p]
    for p in paths:
        print(f"{p.name}: {pilot.ingest(p)} chunks")
    print("Indexed docs:", pilot.index.docs())
