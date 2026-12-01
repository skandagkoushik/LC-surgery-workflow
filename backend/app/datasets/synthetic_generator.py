"""Synthetic Cholec80 / HeiChole / Endoscapes2023-compatible dataset generator.

Generates realistic 1 FPS laparoscopic cholecystectomy MP4 videos with:
- Circular laparoscopic vignette + liver/gallbladder/Calot's triangle/CBD anatomy
- Distinct visual tool geometries for all 7 Cholec80 tools
- Phase-aligned annotations (`videoXX-phase.txt`, `videoXX-tool.txt`)
- Endoscapes-style 3-criteria CVS annotations (`cvs_annotations.json`)
- Both safe cases (CVS achieved before Clipper) and near-miss cases (early Clipper)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from app.config import CHOLEC80_TOOLS, DATA_DIR

CHOLEC80_PHASE_NAMES = [
    "Preparation",
    "CalotTriangleDissection",
    "ClippingCutting",
    "GallbladderDissection",
    "GallbladderPackaging",
    "CleaningCoagulation",
    "GallbladderRetraction",
]


def _draw_tool(frame: np.ndarray, tool_name: str, t_idx: int, w: int, h: int) -> None:
    """Draw a recognizable geometric surgical instrument on the laparoscopic frame."""
    cx, cy = w // 2, h // 2
    dx = int(12 * np.sin(t_idx * 0.7))
    dy = int(8 * np.cos(t_idx * 0.5))

    if tool_name == "Grasper":
        cv2.line(frame, (20, h - 20), (cx - 25 + dx, cy + 5 + dy), (190, 195, 200), 5)
        cv2.line(frame, (cx - 25 + dx, cy + 5 + dy), (cx - 12 + dx, cy - 4 + dy), (220, 225, 230), 3)
        cv2.line(frame, (cx - 25 + dx, cy + 5 + dy), (cx - 12 + dx, cy + 12 + dy), (220, 225, 230), 3)
    elif tool_name == "Hook":
        cv2.line(frame, (w - 20, h - 25), (cx + 15 + dx, cy + dy), (180, 185, 195), 5)
        cv2.ellipse(frame, (cx + 10 + dx, cy - 6 + dy), (10, 10), 0, 90, 270, (240, 210, 80), 3)
    elif tool_name == "Bipolar":
        cv2.line(frame, (w - 15, 30), (cx + 20 + dx, cy + 10 + dy), (60, 120, 210), 5)
        cv2.circle(frame, (cx + 20 + dx, cy + 10 + dy), 5, (255, 220, 100), -1)
    elif tool_name == "Clipper":
        # Distinctive bright-silver/gold applier jaws + metallic clip
        cv2.line(frame, (w - 15, h - 15), (cx + 5 + dx, cy + dy), (210, 215, 225), 7)
        cv2.rectangle(frame, (cx - 4 + dx, cy - 6 + dy), (cx + 10 + dx, cy + 6 + dy), (255, 230, 60), 2)
    elif tool_name == "Scissors":
        cv2.line(frame, (w - 25, h - 10), (cx + 8 + dx, cy + 2 + dy), (200, 200, 210), 5)
        cv2.line(frame, (cx + 8 + dx, cy + 2 + dy), (cx - 6 + dx, cy - 10 + dy), (235, 235, 245), 2)
        cv2.line(frame, (cx + 8 + dx, cy + 2 + dy), (cx - 6 + dx, cy + 14 + dy), (235, 235, 245), 2)
    elif tool_name == "Irrigator":
        cv2.line(frame, (30, 30), (cx - 10 + dx, cy + dy), (170, 210, 230), 6)
        cv2.circle(frame, (cx - 10 + dx, cy + dy), 7, (120, 200, 255), 2)
    elif tool_name == "SpecimenBag":
        overlay = frame.copy()
        cv2.ellipse(overlay, (cx + dx, cy + 10 + dy), (48, 36), 0, 0, 360, (210, 235, 245), -1)
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
        cv2.ellipse(frame, (cx + dx, cy + 10 + dy), (48, 36), 0, 0, 360, (220, 245, 255), 2)


def _render_frame(
    phase_idx: int,
    tools_active: List[str],
    t_idx: int,
    clinic_shift: Tuple[int, int, int] = (0, 0, 0),
    width: int = 320,
    height: int = 240,
) -> np.ndarray:
    """Render a synthetic laparoscopic frame with anatomy + active tools."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Warm peritoneal background
    bg = np.array([55 + clinic_shift[0], 45 + clinic_shift[1], 125 + clinic_shift[2]], dtype=np.int32)
    bg = np.clip(bg, 15, 220).astype(np.uint8)
    frame[:, :] = bg

    # Slight anatomical motion across frames
    ox = int(6 * np.sin(t_idx * 0.35))
    oy = int(4 * np.cos(t_idx * 0.25))

    # Liver lobe (dark reddish-brown)
    cv2.ellipse(frame, (int(width * 0.35) + ox, int(height * 0.25) + oy), (95, 55), -15, 0, 360, (40, 42, 115), -1)

    # Gallbladder (greenish-ochre) - shrinks/detaches in later phases
    if phase_idx < 4:
        gb_center = (int(width * 0.62) + ox, int(height * 0.42) + oy - phase_idx * 4)
        cv2.ellipse(frame, gb_center, (38, 24), 25, 0, 360, (65, 130, 95), -1)

    # Calot's triangle structures: Cystic duct + Common Bile Duct (CBD)
    # CBD landmark (target for CBD origin tracker)
    cbd_p1 = (int(width * 0.48) + ox, int(height * 0.68) + oy)
    cbd_p2 = (int(width * 0.50) + ox, int(height * 0.88) + oy)
    cv2.line(frame, cbd_p1, cbd_p2, (95, 155, 175), 8)
    # Cystic duct branching toward gallbladder
    cd_p2 = (int(width * 0.58) + ox, int(height * 0.50) + oy)
    cv2.line(frame, cbd_p1, cd_p2, (85, 145, 165), 5)

    # Phase-specific visual cues (e.g., cleared triangle in P2/P3, smoke/irrigation in P6)
    if phase_idx >= 2:
        cv2.circle(frame, (int(width * 0.54) + ox, int(height * 0.58) + oy), 12, (60, 70, 145), 2)
    if phase_idx == 5:
        cv2.circle(frame, (int(width * 0.52), int(height * 0.50)), 22, (140, 190, 220), 2)

    # Draw active tools
    for tool in tools_active:
        _draw_tool(frame, tool, t_idx, width, height)

    # Circular laparoscope vignette
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, (width // 2, height // 2), min(width, height) // 2 - 4, 255, -1)
    frame = cv2.bitwise_and(frame, frame, mask=mask)
    return frame


def _case_schedule(near_miss_clipper: bool = False) -> List[Tuple[int, List[str], Dict[str, bool]]]:
    """Return per-second (phase_idx, active_tools, cvs_flags) for a 35-second demo case."""
    timeline: List[Tuple[int, List[str], Dict[str, bool]]] = []
    # P1 Preparation (0..3)
    for _ in range(4):
        timeline.append((0, ["Grasper"], {"c1": False, "c2": False, "c3": False}))
    # P2 Calot triangle dissection (4..12)
    for i in range(9):
        if near_miss_clipper and i >= 6:
            # Near miss: clipper appears while CVS is still unconfirmed!
            timeline.append((1, ["Grasper", "Clipper"], {"c1": True, "c2": False, "c3": False}))
        else:
            c1 = i >= 2
            c2 = i >= 5
            c3 = (not near_miss_clipper) and (i >= 7)
            timeline.append((1, ["Grasper", "Hook"], {"c1": c1, "c2": c2, "c3": c3}))
    # P3 Clipping and cutting (13..18)
    for i in range(6):
        tools = ["Clipper", "Grasper"] if i < 4 else ["Scissors", "Grasper"]
        cvs_done = not near_miss_clipper
        timeline.append((2, tools, {"c1": True, "c2": cvs_done, "c3": cvs_done}))
    # P4 Gallbladder dissection (19..23)
    for _ in range(5):
        timeline.append((3, ["Hook", "Grasper"], {"c1": True, "c2": True, "c3": True}))
    # P5 Gallbladder packaging (24..27)
    for _ in range(4):
        timeline.append((4, ["SpecimenBag", "Grasper"], {"c1": True, "c2": True, "c3": True}))
    # P6 Cleaning and coagulation (28..30)
    for _ in range(3):
        timeline.append((5, ["Irrigator", "Bipolar"], {"c1": True, "c2": True, "c3": True}))
    # P7 Gallbladder retraction (31..34)
    for _ in range(4):
        timeline.append((6, ["Grasper"], {"c1": True, "c2": True, "c3": True}))
    return timeline


def generate_sample_datasets(base_dir: Path | None = None) -> Dict[str, List[str]]:
    """Generate Cholec80-format, HeiChole-format, and Endoscapes-format sample datasets."""
    root = base_dir or DATA_DIR
    cholec_dir = root / "cholec80_sample"
    hei_dir = root / "heichole_sample"
    endo_dir = root / "endoscapes_sample"

    for d in (
        cholec_dir / "videos",
        cholec_dir / "phase_annotations",
        cholec_dir / "tool_annotations",
        hei_dir / "videos",
        hei_dir / "phase_annotations",
        hei_dir / "tool_annotations",
        endo_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    cvs_all: Dict[str, Dict[str, Dict[str, bool]]] = {}
    cholec_splits: Dict[str, str] = {}
    hei_splits: Dict[str, str] = {}

    specs = [
        (cholec_dir, "video01", "train", False, (0, 0, 0)),
        (cholec_dir, "video02", "train", False, (4, -3, 5)),
        (cholec_dir, "video03", "train", False, (-4, 3, -4)),
        (cholec_dir, "video04", "train", True, (2, 2, -2)),
        (cholec_dir, "video05", "test", False, (0, 4, 2)),
        (cholec_dir, "video06", "test", True, (-3, -2, 6)),
        (hei_dir, "heichole_clinicB_01", "test", False, (12, -8, -10)),
        (hei_dir, "heichole_clinicC_01", "test", True, (-10, 10, 8)),
    ]

    created: Dict[str, List[str]] = {"cholec80_sample": [], "heichole_sample": []}

    for ds_dir, case_id, split, near_miss, shift in specs:
        timeline = _case_schedule(near_miss_clipper=near_miss)
        video_path = ds_dir / "videos" / f"{case_id}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 1.0, (320, 240))

        phase_lines = ["Frame\tPhase"]
        tool_lines = ["Frame\t" + "\t".join(CHOLEC80_TOOLS)]
        cvs_all[case_id] = {}

        for t_idx, (phase_idx, active_tools, cvs_flags) in enumerate(timeline):
            frame = _render_frame(phase_idx, active_tools, t_idx, clinic_shift=shift)
            writer.write(frame)
            phase_lines.append(f"{t_idx}\t{CHOLEC80_PHASE_NAMES[phase_idx]}")
            tool_vec = [1 if tool in active_tools else 0 for tool in CHOLEC80_TOOLS]
            tool_lines.append(f"{t_idx}\t" + "\t".join(str(x) for x in tool_vec))
            cvs_all[case_id][str(t_idx)] = cvs_flags

        writer.release()
        (ds_dir / "phase_annotations" / f"{case_id}-phase.txt").write_text(
            "\n".join(phase_lines) + "\n", encoding="utf-8"
        )
        (ds_dir / "tool_annotations" / f"{case_id}-tool.txt").write_text(
            "\n".join(tool_lines) + "\n", encoding="utf-8"
        )

        if ds_dir == cholec_dir:
            cholec_splits[case_id] = split
            created["cholec80_sample"].append(case_id)
        else:
            hei_splits[case_id] = split
            created["heichole_sample"].append(case_id)

    (cholec_dir / "splits.json").write_text(json.dumps(cholec_splits, indent=2), encoding="utf-8")
    (hei_dir / "splits.json").write_text(json.dumps(hei_splits, indent=2), encoding="utf-8")
    (endo_dir / "cvs_annotations.json").write_text(json.dumps(cvs_all, indent=2), encoding="utf-8")

    return created
