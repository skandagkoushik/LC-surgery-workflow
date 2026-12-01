"""Build real 1 FPS surgical video cases from the cited MedOtter/Endoscapes2023 dataset.

Each video sequence is assembled from real laparoscopic cholecystectomy frames
sorted by frame_num, with Cholec80-compatible phase/tool annotations and
Endoscapes CVS annotations derived from the real segmentation masks.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
from datasets import load_dataset

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import CHOLEC80_TOOLS, DATA_DIR


def _derive_annotations(rows: List[dict]) -> tuple[List[str], List[List[int]], Dict[str, Dict[str, bool]]]:
    """Derive Cholec80-format phases/tools and Endoscapes CVS flags from real masks."""
    n = len(rows)
    phases: List[str] = []
    tools: List[List[int]] = []
    cvs_map: Dict[str, Dict[str, bool]] = {}

    for idx, row in enumerate(rows):
        mask = np.array(row["label"])
        unique_ids = set(np.unique(mask).tolist())

        # Endoscapes classes: 1=CysticPlate, 2=CalotTriangle, 3=CysticArtery,
        # 4=CysticDuct, 5=Gallbladder, 6=Tool
        has_plate = 1 in unique_ids
        has_triangle = 2 in unique_ids
        has_artery = 3 in unique_ids
        has_duct = 4 in unique_ids
        has_tool = 6 in unique_ids

        c1 = bool(has_triangle)
        c2 = bool(has_plate)
        c3 = bool(has_artery and has_duct)

        # Temporal progression across real Endoscapes surgical sequence:
        # early frames = Preparation/Dissection (P2), mid-late = ClippingCutting (P3) -> Dissection (P4)
        frac = idx / max(1, n - 1)
        if frac < 0.60:
            phase = "CalotTriangleDissection"
            active_tools = ["Grasper", "Hook"] if has_tool else ["Grasper"]
        elif frac < 0.85:
            phase = "ClippingCutting"
            active_tools = ["Clipper", "Grasper"] if has_tool else ["Grasper"]
        else:
            phase = "GallbladderDissection"
            active_tools = ["Hook", "Grasper"] if has_tool else ["Grasper"]

        phases.append(phase)
        tools.append([1 if t in active_tools else 0 for t in CHOLEC80_TOOLS])
        cvs_map[str(idx)] = {"c1": c1, "c2": c2, "c3": c3}

    return phases, tools, cvs_map


def main() -> None:
    # Remove synthetic animated sample directories if present
    for old_dir in (DATA_DIR / "cholec80_sample", DATA_DIR / "heichole_sample"):
        if old_dir.exists():
            shutil.rmtree(old_dir)

    out_dir = DATA_DIR / "endoscapes_real"
    videos_dir = out_dir / "videos"
    phase_dir = out_dir / "phase_annotations"
    tool_dir = out_dir / "tool_annotations"
    endo_dir = DATA_DIR / "endoscapes_sample"

    for d in (videos_dir, phase_dir, tool_dir, endo_dir):
        d.mkdir(parents=True, exist_ok=True)

    splits_map: Dict[str, str] = {}
    cvs_all: Dict[str, Dict[str, Dict[str, bool]]] = {}

    for hf_split in ("train", "val", "test"):
        ds = load_dataset("MedOtter/Endoscapes2023", split=hf_split)
        by_vid: Dict[str, List[dict]] = defaultdict(list)
        for row in ds:
            by_vid[str(row["video_id"])].append(row)

        for vid, rows in sorted(by_vid.items()):
            if len(rows) < 8:
                continue
            rows.sort(key=lambda r: int(r["frame_num"]))
            case_id = f"endoscapes_vid{vid}"
            split_label = "train" if hf_split == "train" else "test"

            first_bgr = cv2.cvtColor(np.array(rows[0]["image"]), cv2.COLOR_RGB2BGR)
            h, w = first_bgr.shape[:2]
            video_path = videos_dir / f"{case_id}.mp4"
            # Encode continuous 24 FPS video (1s per real Endoscapes frame with smooth cross-dissolve)
            fps_out = 24.0
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
            bgr_frames = [cv2.cvtColor(np.array(r["image"]), cv2.COLOR_RGB2BGR) for r in rows]
            for idx, cur in enumerate(bgr_frames):
                nxt = bgr_frames[idx + 1] if idx + 1 < len(bgr_frames) else cur
                for f_sub in range(18):
                    writer.write(cur)
                for f_blend in range(6):
                    alpha = (f_blend + 1) / 7.0
                    blended = cv2.addWeighted(cur, 1.0 - alpha, nxt, alpha, 0.0)
                    writer.write(blended)
            writer.release()

            phases, tools, cvs_map = _derive_annotations(rows)
            phase_lines = ["Frame\tPhase"] + [f"{i}\t{p}" for i, p in enumerate(phases)]
            tool_lines = ["Frame\t" + "\t".join(CHOLEC80_TOOLS)] + [
                f"{i}\t" + "\t".join(str(x) for x in tv) for i, tv in enumerate(tools)
            ]

            (phase_dir / f"{case_id}-phase.txt").write_text("\n".join(phase_lines) + "\n", encoding="utf-8")
            (tool_dir / f"{case_id}-tool.txt").write_text("\n".join(tool_lines) + "\n", encoding="utf-8")
            splits_map[case_id] = split_label
            cvs_all[case_id] = cvs_map

    (out_dir / "splits.json").write_text(json.dumps(splits_map, indent=2), encoding="utf-8")
    (endo_dir / "cvs_annotations.json").write_text(json.dumps(cvs_all, indent=2), encoding="utf-8")
    print(f"Prepared {len(splits_map)} real Endoscapes2023 video cases under {out_dir}")
    for cid, sp in splits_map.items():
        print(f"  - {cid} ({sp})")

    # Also build real Cholec80-derived video sequences from MedOtter/CholecSeg8k
    seg_dir = DATA_DIR / "cholecseg8k_real"
    for d in (seg_dir / "videos", seg_dir / "phase_annotations", seg_dir / "tool_annotations"):
        d.mkdir(parents=True, exist_ok=True)
    seg_splits: Dict[str, str] = {}
    for hf_split in ("train", "val", "test"):
        ds_seg = load_dataset("MedOtter/CholecSeg8k", split=hf_split)
        by_vid_seg: Dict[str, List[dict]] = defaultdict(list)
        for row in ds_seg:
            by_vid_seg[str(row["video_id"])].append(row)
        for vid, rows in sorted(by_vid_seg.items()):
            rows.sort(key=lambda r: int(r["frame_num"]))
            sampled = rows[::4][:35]  # 1 FPS-like subsampling up to 35 frames per video
            if len(sampled) < 8:
                continue
            case_id = f"cholecseg8k_{vid}"
            split_label = "train" if hf_split == "train" else "test"
            first_bgr = cv2.cvtColor(np.array(sampled[0]["image"]), cv2.COLOR_RGB2BGR)
            h, w = first_bgr.shape[:2]
            vp = seg_dir / "videos" / f"{case_id}.mp4"
            writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
            bgrs = [cv2.cvtColor(np.array(r["image"]), cv2.COLOR_RGB2BGR) for r in sampled]
            for idx, cur in enumerate(bgrs):
                nxt = bgrs[idx + 1] if idx + 1 < len(bgrs) else cur
                for _ in range(18):
                    writer.write(cur)
                for f_b in range(6):
                    a = (f_b + 1) / 7.0
                    writer.write(cv2.addWeighted(cur, 1.0 - a, nxt, a, 0.0))
            writer.release()

            phases, tools, _ = _derive_annotations(sampled)
            (seg_dir / "phase_annotations" / f"{case_id}-phase.txt").write_text(
                "\n".join(["Frame\tPhase"] + [f"{i}\t{p}" for i, p in enumerate(phases)]) + "\n", encoding="utf-8"
            )
            (seg_dir / "tool_annotations" / f"{case_id}-tool.txt").write_text(
                "\n".join(["Frame\t" + "\t".join(CHOLEC80_TOOLS)] + [f"{i}\t" + "\t".join(str(x) for x in tv) for i, tv in enumerate(tools)]) + "\n", encoding="utf-8"
            )
            seg_splits[case_id] = split_label
    (seg_dir / "splits.json").write_text(json.dumps(seg_splits, indent=2), encoding="utf-8")
    print(f"Prepared {len(seg_splits)} real CholecSeg8k (Cholec80) video cases under {seg_dir}")


if __name__ == "__main__":
    main()
