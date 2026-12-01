"""Export all raw surgical videos and cleaned 224x224 frames into an organized folder tree."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import CHOLEC80_PHASES, CHOLEC80_TOOLS, FRAME_HEIGHT, FRAME_WIDTH, ROOT_DIR
from app.datasets.cholec80_loader import discover_cases
from app.services.video_ingest import iter_video_frames_1fps


def main() -> None:
    out_root = ROOT_DIR / "datasets_organized"
    raw_root = out_root / "raw_videos"
    clean_root = out_root / "cleaned_frames"

    cases = discover_cases()
    total_frames_exported = 0

    for case in cases:
        # 1. Copy raw MP4 video organized by dataset / split
        raw_dest_dir = raw_root / case.dataset / case.split
        raw_dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(case.video_path, raw_dest_dir / f"{case.case_id}.mp4")

        # 2. Export all cleaned 224x224 frames + metadata.json per case
        case_clean_dir = clean_root / case.dataset / case.split / case.case_id
        case_clean_dir.mkdir(parents=True, exist_ok=True)

        frame_records = []
        for sec_idx, frame in iter_video_frames_1fps(case.video_path):
            cleaned = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            p_idx = case.phase_labels[sec_idx] if sec_idx < len(case.phase_labels) else 0
            p_info = CHOLEC80_PHASES[p_idx]
            tools = (
                [CHOLEC80_TOOLS[i] for i, v in enumerate(case.tool_labels[sec_idx]) if v == 1]
                if sec_idx < len(case.tool_labels)
                else []
            )
            cvs = case.cvs_frames.get(sec_idx, {})

            fname = f"frame_{sec_idx:04d}_{p_info['id']}.jpg"
            cv2.imwrite(str(case_clean_dir / fname), cleaned, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            total_frames_exported += 1
            frame_records.append(
                {
                    "frame_file": fname,
                    "sec_idx": sec_idx,
                    "phase_id": p_info["id"],
                    "phase_name": p_info["name"],
                    "tools": tools,
                    "cvs": cvs,
                }
            )

        (case_clean_dir / "metadata.json").write_text(
            json.dumps({"case_id": case.case_id, "dataset": case.dataset, "split": case.split, "frames": frame_records}, indent=2),
            encoding="utf-8",
        )

    print(f"Exported {len(cases)} raw videos to: {raw_root}")
    print(f"Exported {total_frames_exported} cleaned 224x224 frames to: {clean_root}")


if __name__ == "__main__":
    main()
