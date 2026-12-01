"""Run the trained ResNet-50 + TeCNO + CBD + Rules pipeline on test cases and export predictions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import CHOLEC80_PHASES, OUTPUTS_DIR, ROOT_DIR
from app.datasets.cholec80_loader import discover_cases
from app.services.pipeline import SurgicalSafetyPipeline
from app.services.video_ingest import iter_video_frames_1fps


def main() -> None:
    pipeline = SurgicalSafetyPipeline()
    pred_root = ROOT_DIR / "datasets_organized" / "model_predictions"
    pred_root.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    test_cases = [
        c for c in discover_cases()
        if c.split == "test" and c.dataset in ("endoscapes2023", "cholecseg8k")
    ]
    # Pick up to 2 Endoscapes + 2 CholecSeg8k cases for visual grid diversity
    preview_ids = {
        c.case_id
        for c in ([x for x in test_cases if x.dataset == "endoscapes2023"][:2]
                  + [x for x in test_cases if x.dataset == "cholecseg8k"][:2])
    }
    preview_tiles = []

    for case in test_cases:
        pipeline.reset_temporal_state()
        pipeline.current_case_id = case.case_id

        frame_preds = []
        correct = 0
        for sec_idx, frame in iter_video_frames_1fps(case.video_path):
            state = pipeline.process_frame(frame, sec_idx, total_frames=len(case.phase_labels))
            gt_idx = case.phase_labels[sec_idx] if sec_idx < len(case.phase_labels) else 0
            gt_id = CHOLEC80_PHASES[gt_idx]["id"]
            pred_id = state["current_phase"]["id"]
            if pred_id == gt_id:
                correct += 1

            cbd = state["cbd_tracking"]
            frame_preds.append(
                {
                    "sec_idx": sec_idx,
                    "gt_phase": gt_id,
                    "predicted_phase": pred_id,
                    "confidence": state["phase_confidence"],
                    "phase_elapsed_seconds": state["phase_elapsed_seconds"],
                    "detected_tools": state["detected_tools"],
                    "cbd_status": cbd["status"],
                    "cbd_confidence": cbd["confidence"],
                    "cbd_bbox": cbd["bbox"],
                    "cbd_warning": cbd["warning"],
                    "automated_cvs": state["automated_cvs"],
                    "show_cvs_checklist": state["rules"]["show_cvs_checklist"],
                    "clipper_alert_active": state["rules"]["clipper_alert_active"],
                }
            )

            # Save a representative annotated frame from 4 diverse test cases
            if case.case_id in preview_ids and len(preview_tiles) < 4 and sec_idx == min(len(case.phase_labels) - 1, 6):
                vis = cv2.resize(frame, (320, 220))
                sx_scale = 320.0 / frame.shape[1]
                sy_scale = 220.0 / frame.shape[0]
                if cbd["status"] == "tracking" and cbd["bbox"]:
                    bx, by, bw, bh = cbd["bbox"]
                    x0, y0 = int(bx * sx_scale), int(by * sy_scale)
                    x1, y1 = int((bx + bw) * sx_scale), int((by + bh) * sy_scale)
                    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 120), 2)
                elif cbd["status"] == "uncertain":
                    cv2.putText(
                        vis,
                        "CBD: UNCERTAIN",
                        (6, 192),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        (0, 165, 255),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.putText(
                    vis,
                    f"{case.case_id[:15]} | Pred:{pred_id} ({int(state['phase_confidence']*100)}%) GT:{gt_id}",
                    (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    (120, 255, 160),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    vis,
                    f"Tools:{','.join(state['detected_tools'])} | CBD:{cbd['status']}",
                    (6, 208),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                preview_tiles.append(vis)

        acc = round(100.0 * correct / max(1, len(frame_preds)), 2)
        out_json = pred_root / f"{case.case_id}_predictions.json"
        out_json.write_text(
            json.dumps({"case_id": case.case_id, "dataset": case.dataset, "accuracy_pct": acc, "frames": frame_preds}, indent=2),
            encoding="utf-8",
        )
        print(f"  {case.case_id:22s} | frames={len(frame_preds):2d} | acc={acc:6.2f}% | saved -> {out_json.name}")

    if preview_tiles:
        row1 = np.hstack(preview_tiles[:2])
        row2 = np.hstack(preview_tiles[2:4]) if len(preview_tiles) >= 4 else row1
        grid = np.vstack([row1, row2]) if len(preview_tiles) >= 4 else row1
        preview_path = OUTPUTS_DIR / "model_recognition_preview.png"
        cv2.imwrite(str(preview_path), grid)
        print(f"Saved model recognition visual preview: {preview_path}")


if __name__ == "__main__":
    main()
