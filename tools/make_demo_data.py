"""Write SAV Viewer's synthetic sample dataset (no real people) to a file, e.g. for tests.

Usage:
    python tools/make_demo_data.py [output.sav] [--seed N]

The data come from savviewer/sample.py, the same generator behind "Try it with sample data".
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from savviewer.sample import write_sample  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default="demo.sav")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    df = write_sample(a.out, a.seed)
    print(f"Wrote {Path(a.out).resolve()} ({len(df)} cases, {df.shape[1]} variables, synthetic)")


if __name__ == "__main__":
    main()
