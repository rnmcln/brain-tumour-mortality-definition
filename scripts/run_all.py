"""Reproduce every reported quantity and figure from the WONDER responses in data/raw/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from btmd import figures, pipeline  # noqa: E402

if __name__ == "__main__":
    pipeline.run()
    figures.run()
    print("results/results.json, results/tables/ and figures/ written")
