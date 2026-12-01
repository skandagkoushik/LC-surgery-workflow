"""Prepare Cholec80, HeiChole, and Endoscapes2023 sample datasets."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.datasets.cholec80_loader import discover_cases
from app.datasets.synthetic_generator import generate_sample_datasets


def main() -> None:
    created = generate_sample_datasets()
    cases = discover_cases()
    print(f"Prepared datasets: {created}")
    print(f"Total discovered surgical cases: {len(cases)}")
    for c in cases:
        print(
            f"  - {c.case_id:20s} | dataset={c.dataset:10s} | split={c.split:5s} "
            f"| frames={len(c.phase_labels):3d} | video={c.video_path}"
        )


if __name__ == "__main__":
    main()
