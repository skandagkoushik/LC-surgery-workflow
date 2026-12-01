"""Display statistics and visual samples of the CLEAN datasets fed into the AI pipeline."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import CHOLEC80_PHASES, CHOLEC80_TOOLS, OUTPUTS_DIR
from app.datasets.cholec80_loader import discover_cases
from app.services.video_ingest import iter_video_frames_1fps, preprocess_for_resnet


def main() -> None:
    cases = discover_cases()
    print("=" * 72)
    print(f"CLEAN PIPELINE DATASETS: {len(cases)} total cases")

    by_ds = Counter(c.dataset for c in cases)
    by_split = Counter(c.split for c in cases)
    phase_counts = Counter()
    tool_counts = Counter()

    for c in cases:
        phase_counts.update(c.phase_labels)
        for tv in c.tool_labels:
            for i, val in enumerate(tv):
                if val == 1:
                    tool_counts[CHOLEC80_TOOLS[i]] += 1

    print(f"  By dataset: {dict(by_ds)}")
    print(f"  By split:   {dict(by_split)}")
    print("  Clean phase distribution (1 FPS):")
    for idx, cnt in sorted(phase_counts.items()):
        p = CHOLEC80_PHASES[idx]
        print(f"    - {p['id']} ({p['name']}): {cnt} frames")
    print(f"  Clean tool occurrences: {dict(tool_counts)}")

    # Sample 4 clean cases (Endoscapes2023 + CholecSeg8k) and show preprocessed 224x224 inputs
    sample_cases = []
    for ds_name in ("endoscapes2023", "cholecseg8k"):
        ds_list = [c for c in cases if c.dataset == ds_name]
        if ds_list:
            sample_cases.extend(ds_list[:2])

    tiles = []
    for c in sample_cases:
        for sec_idx, frame in iter_video_frames_1fps(c.video_path):
            if sec_idx == min(2, max(0, len(c.phase_labels) - 1)):
                tensor = preprocess_for_resnet(frame)
                resized_224 = cv2.resize(frame, (224, 224))
                p_idx = c.phase_labels[sec_idx] if sec_idx < len(c.phase_labels) else 0
                p_id = CHOLEC80_PHASES[p_idx]["id"]
                tools = (
                    [CHOLEC80_TOOLS[i] for i, v in enumerate(c.tool_labels[sec_idx]) if v == 1]
                    if sec_idx < len(c.tool_labels)
                    else []
                )
                cvs = c.cvs_frames.get(sec_idx, {})
                cvs_str = f"CVS={sum(1 for v in cvs.values() if v)}/3" if cvs else "CVS=N/A"
                print(
                    f"  Sample {c.case_id} (sec={sec_idx}) | tensor={tuple(tensor.shape)} "
                    f"mean={tensor.mean():.3f} std={tensor.std():.3f} | {p_id} | tools={tools} | {cvs_str}"
                )
                cv2.putText(
                    resized_224,
                    f"{c.case_id[:16]} | {p_id}",
                    (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (120, 255, 160),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    resized_224,
                    f"{','.join(tools)} | {cvs_str}",
                    (6, 214),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(resized_224)
                break

    if tiles:
        grid = np.hstack(tiles)
        out_path = OUTPUTS_DIR / "clean_pipeline_preview.png"
        cv2.imwrite(str(out_path), grid)
        print(f"\nSaved clean pipeline visual preview: {out_path}")


if __name__ == "__main__":
    main()
