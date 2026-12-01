"""End-to-end pipeline evaluation: phase accuracy, gate timing, alert quality, and latency."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import EVAL_METRICS_PATH
from app.datasets.cholec80_loader import discover_cases
from app.services.pipeline import SurgicalSafetyPipeline
from app.services.video_ingest import iter_video_frames_1fps


def main() -> None:
    pipeline = SurgicalSafetyPipeline()
    cases = [c for c in discover_cases() if c.split == "test"]

    total_frames = 0
    correct_frames = 0
    cholec_correct, cholec_total = 0, 0
    hei_correct, hei_total = 0, 0
    cvs_before_clipper_count = 0
    cases_with_clipper = 0
    false_alerts = 0
    safe_cases = 0
    latencies = []

    for case in cases:
        pipeline.rules.reset_case_state()
        pipeline.cbd_tracker.reset()
        pipeline._feature_history.clear()
        pipeline._ema_probs = None
        pipeline.current_case_id = case.case_id

        cvs_shown_before_clipper = False
        saw_cvs_gate = False
        saw_clipper = False
        case_is_safe = all(
            (v.get("c1") and v.get("c2") and v.get("c3"))
            for t, v in case.cvs_frames.items()
            if t < len(case.phase_labels) and case.phase_labels[t] == 2
        )
        if case_is_safe:
            safe_cases += 1

        for sec_idx, frame in iter_video_frames_1fps(case.video_path):
            state = pipeline.process_frame(frame, sec_idx, total_frames=len(case.phase_labels))
            latencies.append(state["latency_ms"])

            gt_phase = case.phase_labels[sec_idx]
            pred_phase = state["predicted_phase"]["index"]
            is_correct = int(gt_phase == pred_phase)
            total_frames += 1
            correct_frames += is_correct
            if "heichole" in case.dataset:
                hei_total += 1
                hei_correct += is_correct
            else:
                cholec_total += 1
                cholec_correct += is_correct

            if state["rules"]["show_cvs_checklist"]:
                saw_cvs_gate = True

            # Simulate surgeon confirming CVS when all 3 criteria are visible in Endoscapes GT
            cvs_gt = case.cvs_frames.get(sec_idx, {})
            if cvs_gt.get("c1") and cvs_gt.get("c2") and cvs_gt.get("c3"):
                pipeline.rules.confirm_all_cvs()

            if "Clipper" in state["detected_tools"] and not saw_clipper:
                saw_clipper = True
                cases_with_clipper += 1
                if saw_cvs_gate:
                    cvs_before_clipper_count += 1

            if case_is_safe and state["rules"]["newly_triggered_alert"]:
                false_alerts += 1

        if saw_cvs_gate and saw_clipper:
            cvs_shown_before_clipper = True

    cholec_acc = round(100.0 * cholec_correct / max(1, cholec_total), 2)
    hei_acc = round(100.0 * hei_correct / max(1, hei_total), 2)
    gate_timing_pct = round(100.0 * cvs_before_clipper_count / max(1, cases_with_clipper), 2)
    false_alerts_per_video = round(false_alerts / max(1, safe_cases), 3)
    avg_latency_ms = round(sum(latencies) / max(1, len(latencies)), 2)

    existing = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8")) if EVAL_METRICS_PATH.exists() else {}
    existing.update(
        {
            "cholec80_test_phase_accuracy_pct": cholec_acc,
            "heichole_external_phase_accuracy_pct": hei_acc,
            "generalization_drop_pct": round(cholec_acc - hei_acc, 2),
            "gate_timing_cvs_before_clipper_pct": gate_timing_pct,
            "false_alerts_per_safe_video": false_alerts_per_video,
            "avg_end_to_end_latency_ms_per_frame": avg_latency_ms,
        }
    )
    EVAL_METRICS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print("End-to-End Evaluation Results:")
    print(json.dumps(existing, indent=2))


if __name__ == "__main__":
    main()
