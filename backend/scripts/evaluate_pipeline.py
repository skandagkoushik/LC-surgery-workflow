"""End-to-end pipeline evaluation: phase accuracy, gate timing, alert quality, and latency."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import EVAL_METRICS_PATH, ROOT_DIR, TECNO_CHECKPOINT_PATH
from app.datasets.cholec80_loader import discover_cases
from app.services.pipeline import SurgicalSafetyPipeline
from app.services.video_ingest import iter_video_frames_1fps


def main() -> None:
    pipeline = SurgicalSafetyPipeline()
    cases = [
        c for c in discover_cases()
        if c.split == "test" and c.dataset in ("endoscapes2023", "cholecseg8k")
    ]

    total_frames = 0
    correct_frames = 0
    endo_correct, endo_total = 0, 0
    seg8k_correct, seg8k_total = 0, 0
    hei_correct, hei_total = 0, 0
    cvs_before_clipper_count = 0
    cases_with_clipper = 0
    false_alerts = 0
    safe_cases = 0
    cbd_track_frames = 0
    cbd_eval_frames = 0
    auto_cvs_correct = 0
    auto_cvs_total = 0
    latencies = []

    for case in cases:
        pipeline.reset_temporal_state()
        pipeline.current_case_id = case.case_id

        saw_cvs_gate = False
        saw_clipper = False
        # Only cases with CVS ground truth can be evaluated as CVS-verified safe cases
        has_p3_cvs = any(
            t < len(case.phase_labels) and case.phase_labels[t] == 2 and t in case.cvs_frames
            for t in case.cvs_frames
        )
        case_is_safe = bool(case.cvs_frames) and has_p3_cvs and all(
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
            elif "endoscapes" in case.dataset:
                endo_total += 1
                endo_correct += is_correct
            else:
                seg8k_total += 1
                seg8k_correct += is_correct

            cbd = state["cbd_tracking"]
            if cbd["status"] != "uninitialized":
                cbd_eval_frames += 1
                if cbd["status"] == "tracking":
                    cbd_track_frames += 1

            if state["rules"]["show_cvs_checklist"]:
                saw_cvs_gate = True

            # Compare automated CVS vs Endoscapes GT and confirm CVS when GT criteria are met
            cvs_gt = case.cvs_frames.get(sec_idx, {})
            if cvs_gt:
                auto_cvs = state["automated_cvs"]
                for gt_key, auto_key in (("c1", "cvs_1"), ("c2", "cvs_2"), ("c3", "cvs_3")):
                    if gt_key in cvs_gt and auto_key in auto_cvs:
                        auto_cvs_total += 1
                        if bool(auto_cvs[auto_key]["met"]) == bool(cvs_gt[gt_key]):
                            auto_cvs_correct += 1
                if cvs_gt.get("c1") and cvs_gt.get("c2") and cvs_gt.get("c3"):
                    pipeline.rules.confirm_all_cvs()

            gt_clipper = (
                sec_idx < len(case.tool_labels) and len(case.tool_labels[sec_idx]) > 4 and case.tool_labels[sec_idx][4] == 1
            )
            if ("Clipper" in state["detected_tools"] or gt_clipper) and not saw_clipper:
                saw_clipper = True
                cases_with_clipper += 1
                if saw_cvs_gate:
                    cvs_before_clipper_count += 1

            if case_is_safe and state["rules"]["newly_triggered_alert"]:
                false_alerts += 1

    overall_acc = round(100.0 * correct_frames / max(1, total_frames), 2)
    endo_acc = round(100.0 * endo_correct / max(1, endo_total), 2)
    seg8k_acc = round(100.0 * seg8k_correct / max(1, seg8k_total), 2)
    hei_acc = round(100.0 * hei_correct / max(1, hei_total), 2) if hei_total else 0.0
    gate_timing_pct = round(100.0 * cvs_before_clipper_count / max(1, cases_with_clipper), 2) if cases_with_clipper else 0.0
    false_alerts_per_video = round(false_alerts / max(1, safe_cases), 3) if safe_cases else 0.0
    cbd_track_pct = round(100.0 * cbd_track_frames / max(1, cbd_eval_frames), 2)
    auto_cvs_acc = round(100.0 * auto_cvs_correct / max(1, auto_cvs_total), 2)
    avg_latency_ms = round(sum(latencies) / max(1, len(latencies)), 2)

    existing = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8")) if EVAL_METRICS_PATH.exists() else {}
    try:
        ckpt_str = str(TECNO_CHECKPOINT_PATH.relative_to(ROOT_DIR)).replace("\\", "/")
    except ValueError:
        ckpt_str = str(TECNO_CHECKPOINT_PATH)
    existing.update(
        {
            "checkpoint": ckpt_str,
            "cholec80_test_phase_accuracy_pct": overall_acc,
            "endoscapes_test_phase_accuracy_pct": endo_acc,
            "cholecseg8k_test_phase_accuracy_pct": seg8k_acc,
            "heichole_external_phase_accuracy_pct": hei_acc,
            "generalization_drop_pct": round(overall_acc - hei_acc, 2) if hei_total else 0.0,
            "gate_timing_cvs_before_clipper_pct": gate_timing_pct,
            "false_alerts_per_safe_video": false_alerts_per_video,
            "cbd_tracking_rate_pct": cbd_track_pct,
            "automated_cvs_criteria_accuracy_pct": auto_cvs_acc,
            "avg_end_to_end_latency_ms_per_frame": avg_latency_ms,
        }
    )
    EVAL_METRICS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print("End-to-End Evaluation Results:")
    print(json.dumps(existing, indent=2))


if __name__ == "__main__":
    main()
