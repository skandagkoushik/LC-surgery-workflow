"""Build the complete `final_demo` dataset suite from all available local/downloaded sources.

Sources integrated with verified real ground-truth labels:
1. Full Endoscapes2023 (`ali-sh07/endoscapes`): 201 videos, 58,585 frames (1 FPS),
   11,090 expert-annotated CVS keyframes (C1, C2, C3) and COCO anatomy/tool bboxes.
2. Full CholecSeg8k (`MedOtter/CholecSeg8k`): 17 videos, 8,080 frames with 13-class
   pixel-level segmentation masks (including real Grasper=31, Hook=32, Gallbladder=22,
   Cystic Duct=25).

Outputs in the repository's organizational format:
- `data/final_demo/` (videos, phase_annotations, tool_annotations, splits.json,
  cvs_annotations.json, bbox_annotations.json, manifest.json)
- `datasets_organized/final_demo/raw_videos/{train,val,test}/`
- `datasets_organized/final_demo/cleaned_frames/{train,val,test}/<case_id>/`
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
from datasets import load_dataset

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import CHOLEC80_TOOLS, DATA_DIR, FRAME_HEIGHT, FRAME_WIDTH, ROOT_DIR

ENDOSCAPES_ZIP = Path(
    r"C:\Users\skand\.cache\huggingface\hub\datasets--ali-sh07--endoscapes\snapshots\03ff26962ead318154911251dd06f730bcb1f625\endoscapes.zip"
)

# Verified CholecSeg8k watershed pixel IDs
CHOLECSEG_ID_GRASPER = 31
CHOLECSEG_ID_HOOK = 32
CHOLECSEG_ID_GALLBLADDER = 22
CHOLECSEG_ID_CYSTIC_DUCT = 25
CHOLECSEG_ID_LIVER = 21
CHOLECSEG_ID_CONNECTIVE = 23
CHOLECSEG_ID_BLOOD = 24


def _mask_bbox(mask_2d: np.ndarray, cls_id: int) -> List[int] | None:
    ys, xs = np.where(mask_2d == cls_id)
    if ys.size < 16:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [x0, y0, max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)]


def _write_mp4_from_jpegs_or_bgrs(
    items: List[np.ndarray],
    out_mp4: Path,
    fps: float = 2.0,
) -> None:
    """Write a continuous MP4 at `fps` (2 copies per 1s frame so 1 FPS & continuous loaders align)."""
    h, w = items[0].shape[:2]
    copies = max(1, int(round(fps)))
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in items:
        for _ in range(copies):
            writer.write(frame)
    writer.release()


def build_final_demo() -> None:
    t0 = time.time()
    data_root = DATA_DIR / "final_demo"
    videos_dir = data_root / "videos"
    phase_dir = data_root / "phase_annotations"
    tool_dir = data_root / "tool_annotations"

    org_root = ROOT_DIR / "datasets_organized" / "final_demo"
    org_raw = org_root / "raw_videos"
    org_clean = org_root / "cleaned_frames"

    for d in (videos_dir, phase_dir, tool_dir, org_raw, org_clean):
        d.mkdir(parents=True, exist_ok=True)

    splits_map: Dict[str, str] = {}
    cvs_all: Dict[str, Dict[str, Dict[str, Any]]] = {}
    bbox_all: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    case_meta: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. Full Endoscapes2023 (201 videos, 58,585 frames)
    # ------------------------------------------------------------------
    if not ENDOSCAPES_ZIP.exists():
        raise FileNotFoundError(f"Missing Endoscapes zip: {ENDOSCAPES_ZIP}")

    print("Reading Full Endoscapes2023 metadata & COCO annotations...")
    with zipfile.ZipFile(ENDOSCAPES_ZIP) as zf:
        vid_split: Dict[str, str] = {}
        for sp_name, txt_name in (
            ("train", "endoscapes/train_vids.txt"),
            ("val", "endoscapes/val_vids.txt"),
            ("test", "endoscapes/test_vids.txt"),
        ):
            for line in zf.read(txt_name).decode("utf-8").splitlines():
                v = line.strip()
                if v:
                    vid_split[str(int(round(float(v))))] = sp_name

        # Parse all_metadata.csv for every 1 FPS frame's CVS scores
        meta_csv = zf.read("endoscapes/all_metadata.csv").decode("utf-8")
        meta_by_vid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in csv.DictReader(io.StringIO(meta_csv)):
            meta_by_vid[str(row["vid"]).strip()].append(
                {
                    "frame_num": int(row["frame"]),
                    "c1_prob": float(row["C1"]),
                    "c2_prob": float(row["C2"]),
                    "c3_prob": float(row["C3"]),
                    "is_ds_keyframe": row["is_ds_keyframe"].strip().lower() == "true",
                }
            )

        # Parse COCO bounding boxes & categories from train/val/test annotation_ds_coco.json
        coco_by_vid_frame: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
        cat_names: Dict[int, str] = {}
        for sp_name in ("train", "val", "test"):
            coco = json.loads(zf.read(f"endoscapes/{sp_name}/annotation_ds_coco.json").decode("utf-8"))
            for c in coco.get("categories", []):
                cat_names[int(c["id"])] = c["name"]
            img_lookup = {int(im["id"]): im for im in coco.get("images", [])}
            for ann in coco.get("annotations", []):
                im = img_lookup.get(int(ann["image_id"]))
                if im is None:
                    continue
                fname = im["file_name"]
                vid_str = str(im["video_id"])
                fnum = int(fname.rsplit("_", 1)[-1].split(".")[0])
                coco_by_vid_frame[(vid_str, fnum)].append(
                    {
                        "category_id": int(ann["category_id"]),
                        "category": cat_names.get(int(ann["category_id"]), str(ann["category_id"])),
                        "bbox": [round(float(x), 1) for x in ann["bbox"]],
                    }
                )

        # Index actual JPEG files in endoscapes/{train,val,test}/ (endoscapes/all/ contains symlinks)
        all_jpg_by_vid: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
        for name in zf.namelist():
            if not name.endswith(".jpg"):
                continue
            parts = name.split("/")
            if len(parts) == 3 and parts[1] in ("train", "val", "test"):
                base = parts[2]
                if "_" not in base:
                    continue
                vid_part, frame_part = base.split("_", 1)
                fnum = int(frame_part.split(".")[0])
                all_jpg_by_vid[vid_part].append((fnum, name))

        endo_total_frames = 0
        sorted_vids = sorted(all_jpg_by_vid, key=lambda s: int(s))
        for v_idx, vid_str in enumerate(sorted_vids, start=1):
            entries = sorted(all_jpg_by_vid[vid_str], key=lambda x: x[0])
            split_label = vid_split.get(vid_str, "train")
            case_id = f"final_demo_endo_vid{int(vid_str):03d}"

            meta_lookup = {m["frame_num"]: m for m in meta_by_vid.get(vid_str, [])}
            bgr_frames: List[np.ndarray] = []
            phase_lines = ["Frame\tPhase"]
            tool_lines = ["Frame\t" + "\t".join(CHOLEC80_TOOLS)]
            cvs_map: Dict[str, Dict[str, Any]] = {}
            bbox_map: Dict[str, List[Dict[str, Any]]] = {}
            clean_records: List[Dict[str, Any]] = []

            case_clean_dir = org_clean / split_label / case_id
            case_clean_dir.mkdir(parents=True, exist_ok=True)

            for idx, (fnum, zip_member) in enumerate(entries):
                raw_bytes = zf.read(zip_member)
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                bgr_frames.append(bgr)

                m = meta_lookup.get(
                    fnum,
                    {"c1_prob": 0.0, "c2_prob": 0.0, "c3_prob": 0.0, "is_ds_keyframe": False},
                )
                c1 = m["c1_prob"] >= 0.5
                c2 = m["c2_prob"] >= 0.5
                c3 = m["c3_prob"] >= 0.5

                bboxes = coco_by_vid_frame.get((vid_str, fnum), [])
                has_generic_tool = any(b["category"] == "tool" for b in bboxes)

                # Official Endoscapes2023 definition: Calot triangle dissection (P2) prior to clip/cut
                phase_lines.append(f"{idx}\tCalotTriangleDissection")
                # Tool subtype is not differentiated in Endoscapes COCO ('tool' only); leave subtype 0
                tool_lines.append(f"{idx}\t" + "\t".join("0" for _ in CHOLEC80_TOOLS))

                cvs_entry = {
                    "c1": c1,
                    "c2": c2,
                    "c3": c3,
                    "c1_prob": round(m["c1_prob"], 3),
                    "c2_prob": round(m["c2_prob"], 3),
                    "c3_prob": round(m["c3_prob"], 3),
                    "is_ds_keyframe": m["is_ds_keyframe"],
                    "has_generic_tool": has_generic_tool,
                    "orig_frame_num": fnum,
                }
                cvs_map[str(idx)] = cvs_entry
                if bboxes:
                    bbox_map[str(idx)] = bboxes

                fname = f"frame_{idx:04d}_P2.jpg"
                resized = cv2.resize(bgr, (FRAME_WIDTH, FRAME_HEIGHT))
                cv2.imwrite(str(case_clean_dir / fname), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                clean_records.append(
                    {
                        "frame_file": fname,
                        "sec_idx": idx,
                        "orig_frame_num": fnum,
                        "phase_id": "P2",
                        "phase_supervised": True,
                        "tool_subtype_supervised": False,
                        "has_generic_tool": has_generic_tool,
                        "cvs": cvs_entry,
                        "bboxes": bboxes,
                    }
                )
                endo_total_frames += 1

            if not bgr_frames:
                continue

            vid_out = videos_dir / f"{case_id}.mp4"
            _write_mp4_from_jpegs_or_bgrs(bgr_frames, vid_out, fps=2.0)
            raw_dest = org_raw / split_label
            raw_dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(vid_out, raw_dest / f"{case_id}.mp4")
            print(f"  CholecSeg8k exported {case_id} ({len(bgr_frames)} frames, {time.time()-t0:.1f}s)", flush=True)

            (phase_dir / f"{case_id}-phase.txt").write_text("\n".join(phase_lines) + "\n", encoding="utf-8")
            (tool_dir / f"{case_id}-tool.txt").write_text("\n".join(tool_lines) + "\n", encoding="utf-8")
            (case_clean_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "case_id": case_id,
                        "dataset": "final_demo",
                        "source_dataset": "endoscapes2023_full",
                        "split": split_label,
                        "frames": clean_records,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            splits_map[case_id] = split_label
            cvs_all[case_id] = cvs_map
            bbox_all[case_id] = bbox_map
            case_meta[case_id] = {
                "source": "endoscapes2023_full",
                "split": split_label,
                "num_frames": len(bgr_frames),
                "phase_supervised": True,
                "tool_subtype_supervised": False,
                "cvs_supervised": True,
            }

        print(f"Endoscapes2023 full export complete: {len(all_jpg_by_vid)} videos, {endo_total_frames} frames in {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # 2. Full CholecSeg8k (17 videos, 8,080 frames, verified mask IDs)
    # ------------------------------------------------------------------
    print("Exporting Full CholecSeg8k (all 8,080 frames with verified mask IDs)...")
    seg_total_frames = 0
    for hf_split in ("train", "val", "test"):
        ds_seg = load_dataset("MedOtter/CholecSeg8k", split=hf_split)
        by_vid: Dict[str, List[dict]] = defaultdict(list)
        for row in ds_seg:
            by_vid[str(row["video_id"])].append(row)

        for vid_name, rows in sorted(by_vid.items()):
            # Sort chronologically by clip start + frame_num
            rows.sort(key=lambda r: (int(r["clip_name"].rsplit("_", 1)[-1]), int(r["frame_num"])))
            case_id = f"final_demo_seg8k_{vid_name}"
            split_label = hf_split

            bgr_frames = []
            phase_lines = ["Frame\tPhase"]
            tool_lines = ["Frame\t" + "\t".join(CHOLEC80_TOOLS)]
            bbox_map = {}
            clean_records = []

            case_clean_dir = org_clean / split_label / case_id
            case_clean_dir.mkdir(parents=True, exist_ok=True)

            for idx, r in enumerate(rows):
                bgr = cv2.cvtColor(np.array(r["image"]), cv2.COLOR_RGB2BGR)
                mask = np.array(r["label"])
                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                uids = set(np.unique(mask).tolist())

                has_grasper = CHOLECSEG_ID_GRASPER in uids
                has_hook = CHOLECSEG_ID_HOOK in uids
                has_gb = CHOLECSEG_ID_GALLBLADDER in uids
                has_cd = CHOLECSEG_ID_CYSTIC_DUCT in uids

                active_tools = []
                if has_grasper:
                    active_tools.append("Grasper")
                if has_hook:
                    active_tools.append("Hook")

                # CholecSeg8k frames span dissection/calot/gallbladder clips without per-frame phase TXT;
                # mark phase_supervised=False in metadata so training never uses unverified phase labels.
                phase_id = "P2"
                phase_name = "CalotTriangleDissection"
                phase_lines.append(f"{idx}\t{phase_name}")
                tool_lines.append(
                    f"{idx}\t" + "\t".join("1" if t in active_tools else "0" for t in CHOLEC80_TOOLS)
                )

                bboxes = []
                for cid_val, cname in (
                    (CHOLECSEG_ID_GRASPER, "grasper"),
                    (CHOLECSEG_ID_HOOK, "hook"),
                    (CHOLECSEG_ID_GALLBLADDER, "gallbladder"),
                    (CHOLECSEG_ID_CYSTIC_DUCT, "cystic_duct"),
                ):
                    bb = _mask_bbox(mask, cid_val)
                    if bb is not None:
                        bboxes.append({"category": cname, "bbox": bb})
                if bboxes:
                    bbox_map[str(idx)] = bboxes

                bgr_frames.append(bgr)
                fname = f"frame_{idx:04d}_{phase_id}.jpg"
                resized = cv2.resize(bgr, (FRAME_WIDTH, FRAME_HEIGHT))
                cv2.imwrite(str(case_clean_dir / fname), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                clean_records.append(
                    {
                        "frame_file": fname,
                        "sec_idx": idx,
                        "clip_name": r["clip_name"],
                        "orig_frame_num": int(r["frame_num"]),
                        "phase_id": phase_id,
                        "phase_supervised": False,
                        "tool_subtype_supervised": True,
                        "tools": active_tools,
                        "has_gallbladder": has_gb,
                        "has_cystic_duct": has_cd,
                        "bboxes": bboxes,
                    }
                )
                seg_total_frames += 1

            vid_out = videos_dir / f"{case_id}.mp4"
            _write_mp4_from_jpegs_or_bgrs(bgr_frames, vid_out, fps=2.0)
            raw_dest = org_raw / split_label
            raw_dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(vid_out, raw_dest / f"{case_id}.mp4")
            print(f"  CholecSeg8k exported {case_id} ({len(bgr_frames)} frames, {time.time()-t0:.1f}s)", flush=True)

            (phase_dir / f"{case_id}-phase.txt").write_text("\n".join(phase_lines) + "\n", encoding="utf-8")
            (tool_dir / f"{case_id}-tool.txt").write_text("\n".join(tool_lines) + "\n", encoding="utf-8")
            (case_clean_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "case_id": case_id,
                        "dataset": "final_demo",
                        "source_dataset": "cholecseg8k_full",
                        "split": split_label,
                        "frames": clean_records,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            splits_map[case_id] = split_label
            bbox_all[case_id] = bbox_map
            case_meta[case_id] = {
                "source": "cholecseg8k_full",
                "split": split_label,
                "num_frames": len(bgr_frames),
                "phase_supervised": False,
                "tool_subtype_supervised": True,
                "cvs_supervised": False,
            }

    (data_root / "splits.json").write_text(json.dumps(splits_map, indent=2), encoding="utf-8")
    (data_root / "cvs_annotations.json").write_text(json.dumps(cvs_all, indent=2), encoding="utf-8")
    (data_root / "bbox_annotations.json").write_text(json.dumps(bbox_all, indent=2), encoding="utf-8")
    manifest = {
        "label": "final_demo",
        "total_cases": len(splits_map),
        "endoscapes_frames": endo_total_frames,
        "cholecseg8k_frames": seg_total_frames,
        "total_frames": endo_total_frames + seg_total_frames,
        "cases": case_meta,
    }
    (data_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (org_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Built final_demo dataset: {len(splits_map)} cases, "
        f"{endo_total_frames + seg_total_frames} total frames in {time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    build_final_demo()
