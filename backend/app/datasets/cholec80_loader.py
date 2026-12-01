"""Loaders for Cholec80, HeiChole, and Endoscapes2023 annotation formats."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from app.config import CHOLEC80_PHASES, CHOLEC80_TOOLS, DATA_DIR

PHASE_NAME_TO_IDX: Dict[str, int] = {
    "Preparation": 0,
    "CalotTriangleDissection": 1,
    "Calot triangle dissection": 1,
    "ClippingCutting": 2,
    "Clipping and cutting": 2,
    "GallbladderDissection": 3,
    "Gallbladder dissection": 3,
    "GallbladderPackaging": 4,
    "Gallbladder packaging": 4,
    "CleaningCoagulation": 5,
    "Cleaning and coagulation": 5,
    "GallbladderRetraction": 6,
    "Gallbladder retraction": 6,
}


@dataclass
class SurgicalCase:
    case_id: str
    dataset: str
    split: str
    video_path: Path
    phase_labels: List[int]
    tool_labels: List[List[int]]
    cvs_frames: Dict[int, Dict[str, bool]]


def parse_cholec80_phase_file(path: Path, sample_fps: int = 1, source_fps: int = 25) -> List[int]:
    """Parse Cholec80 `videoXX-phase.txt` (Frame\tPhase) into 1 FPS phase indices."""
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    labels: List[int] = []
    step = max(1, source_fps // sample_fps)
    for line in lines[1:]:
        parts = line.strip().split("\t")
        if len(parts) < 2:
            continue
        frame_idx = int(parts[0])
        if frame_idx % step != 0:
            continue
        phase_name = parts[1].strip()
        labels.append(PHASE_NAME_TO_IDX.get(phase_name, 0))
    return labels


def parse_cholec80_tool_file(path: Path) -> List[List[int]]:
    """Parse Cholec80 `videoXX-tool.txt` (Frame + 7 binary tool columns)."""
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    tool_rows: List[List[int]] = []
    for line in lines[1:]:
        parts = line.strip().split("\t")
        if len(parts) < 1 + len(CHOLEC80_TOOLS):
            continue
        tool_rows.append([int(x) for x in parts[1 : 1 + len(CHOLEC80_TOOLS)]])
    return tool_rows


def load_cvs_annotations(path: Optional[Path]) -> Dict[str, Dict[int, Dict[str, bool]]]:
    """Load Endoscapes2023-style CVS annotations keyed by case_id -> frame_idx."""
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[int, Dict[str, bool]]] = {}
    for case_id, frames in raw.items():
        out[case_id] = {int(k): v for k, v in frames.items()}
    return out


def discover_cases(base_dir: Optional[Path] = None) -> List[SurgicalCase]:
    """Discover Cholec80, HeiChole, and Endoscapes-annotated cases under `data/`."""
    root = base_dir or DATA_DIR
    cvs_all = load_cvs_annotations(root / "endoscapes_sample" / "cvs_annotations.json")
    final_demo_cvs = load_cvs_annotations(root / "final_demo" / "cvs_annotations.json")
    cvs_all.update(final_demo_cvs)
    cases: List[SurgicalCase] = []

    dataset_dirs = [
        ("endoscapes2023", root / "endoscapes_real"),
        ("cholecseg8k", root / "cholecseg8k_real"),
        ("final_demo", root / "final_demo"),
        ("cholec80_official", root / "cholec80"),
        ("heichole_official", root / "heichole"),
        ("uploaded", root / "uploaded"),
    ]

    for ds_name, ds_dir in dataset_dirs:
        if not ds_dir.exists():
            continue
        videos_dir = ds_dir / "videos"
        phase_dir = ds_dir / "phase_annotations"
        tool_dir = ds_dir / "tool_annotations"
        meta_file = ds_dir / "splits.json"
        splits = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}

        if not videos_dir.exists():
            continue
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        video_paths = [
            p for p in sorted(videos_dir.iterdir())
            if p.is_file() and p.suffix.lower() in video_exts
        ]
        for video_path in video_paths:
            case_id = video_path.stem
            phase_file = phase_dir / f"{case_id}-phase.txt"
            tool_file = tool_dir / f"{case_id}-tool.txt"
            phase_labels = (
                parse_cholec80_phase_file(phase_file, sample_fps=1, source_fps=1)
                if phase_file.exists()
                else []
            )
            tool_labels = parse_cholec80_tool_file(tool_file) if tool_file.exists() else []
            cases.append(
                SurgicalCase(
                    case_id=case_id,
                    dataset=ds_name,
                    split=splits.get(case_id, "test" if "heichole" in ds_name else "train"),
                    video_path=video_path,
                    phase_labels=phase_labels,
                    tool_labels=tool_labels,
                    cvs_frames=cvs_all.get(case_id, {}),
                )
            )
    return cases
