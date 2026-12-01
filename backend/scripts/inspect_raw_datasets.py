"""Display statistics and visual samples of the RAW HuggingFace datasets
(MedOtter/Endoscapes2023 and MedOtter/CholecSeg8k) before pipeline cleaning.
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
from datasets import load_dataset

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import OUTPUTS_DIR


def _colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Map integer segmentation mask IDs (or RGB masks) to BGR for visualization."""
    if mask.ndim == 3:
        return cv2.cvtColor(mask, cv2.COLOR_RGB2BGR)
    palette = {
        0: (20, 20, 20),
        1: (255, 180, 60),
        2: (80, 220, 100),
        3: (60, 60, 240),
        4: (240, 220, 70),
        5: (180, 90, 220),
        6: (240, 240, 240),
        255: (90, 90, 90),
    }
    h, w = mask.shape[:2]
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    for k, color in palette.items():
        vis[mask == k] = color
    return vis


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    tiles = []

    for repo_name in ("MedOtter/Endoscapes2023", "MedOtter/CholecSeg8k"):
        print("=" * 72)
        print(f"RAW DATASET: {repo_name}")
        for split in ("train", "val", "test"):
            ds = load_dataset(repo_name, split=split)
            vids = Counter(str(x) for x in ds["video_id"])
            sample = ds[0]
            img_size = getattr(sample["image"], "size", None)
            mask_vals = sorted(set(np.unique(np.array(sample["label"])).tolist()))
            print(
                f"  split={split:5s} | rows={len(ds):4d} | unique_videos={len(vids):2d} "
                f"| image_size={img_size} | sample_mask_ids={mask_vals}"
            )

            if split == "train":
                for idx in (0, min(10, len(ds) - 1)):
                    row = ds[idx]
                    bgr = cv2.cvtColor(np.array(row["image"]), cv2.COLOR_RGB2BGR)
                    bgr = cv2.resize(bgr, (320, 180))
                    mask_vis = cv2.resize(_colorize_mask(np.array(row["label"])), (320, 180), interpolation=cv2.INTER_NEAREST)
                    pair = np.hstack([bgr, mask_vis])
                    cv2.putText(
                        pair,
                        f"RAW {repo_name.split('/')[-1]} | vid={row['video_id']} f={row['frame_num']}",
                        (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    tiles.append(pair)

    if tiles:
        grid = np.vstack(tiles)
        out_path = OUTPUTS_DIR / "raw_datasets_preview.png"
        cv2.imwrite(str(out_path), grid)
        print(f"\nSaved raw dataset visual preview: {out_path}")


if __name__ == "__main__":
    main()
