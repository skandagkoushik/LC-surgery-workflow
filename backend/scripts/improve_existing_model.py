"""Fast, regularized multi-task improvement for the existing ConvNeXt-Small + TeCNO model (Phases 2-4).

Starts from the existing fine-tuned ConvNeXt-Small checkpoint and improves:
1. `cvs_head` & `anatomy_head`: focal BCE loss + strong feature dropout + backbone top-block fine-tuning
   (reduces CVS train->val overfitting and boosts CVS Macro-F1).
2. `tool_head`: joint calibration across `final_demo` CholecSeg8k masks + Endoscapes Clipper/Hook cases
   with strong feature dropout & Gaussian augmentation.
3. `tecno`: balanced P2/P3/P4 sequence training with Truncated-MSE temporal smoothness (`T-MSE`) and
   sub-window sequence augmentation so `P2 -> P3 -> P4` transitions generalize cleanly.

Saves FP16 checkpoint (`< 96 MiB`, GitHub-compatible) back to `models/tecno_baseline.pt`.
Strictly evaluates held-out `test` splits without data leakage.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import (
    CHOLEC80_PHASES,
    CHOLEC80_TOOLS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    OUTPUTS_DIR,
    ROOT_DIR,
    TECNO_CHECKPOINT_PATH,
)
from app.datasets.cholec80_loader import discover_cases
from app.models.feature_extractor import ResNet50ToolEncoder
from app.models.tecno_tcn import TeCNOCausalTCN

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ANATOMY_CATS = [
    "cystic_plate",
    "calot_triangle",
    "cystic_artery",
    "cystic_duct",
    "gallbladder",
    "tool",
]
ANATOMY_IDX = {c: i for i, c in enumerate(ANATOMY_CATS)}


def _load_frame_tensor(img_path: Path, augment: bool = False) -> torch.Tensor:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return torch.zeros(3, FRAME_HEIGHT, FRAME_WIDTH, dtype=torch.float32)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != FRAME_HEIGHT or rgb.shape[1] != FRAME_WIDTH:
        rgb = cv2.resize(rgb, (FRAME_WIDTH, FRAME_HEIGHT))
    if augment:
        if np.random.rand() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        # Mild rotation/scale crop + surgical lighting jitter to curb CholecSeg8k/CVS overfitting
        if np.random.rand() < 0.5:
            h, w = rgb.shape[:2]
            ch, cw = int(h * 0.90), int(w * 0.90)
            y0 = int(np.random.randint(0, h - ch + 1))
            x0 = int(np.random.randint(0, w - cw + 1))
            rgb = cv2.resize(rgb[y0 : y0 + ch, x0 : x0 + cw], (FRAME_WIDTH, FRAME_HEIGHT))
        alpha = float(np.random.uniform(0.82, 1.18))
        beta = float(np.random.uniform(-16.0, 16.0))
        rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm).permute(2, 0, 1)


class FinalDemoFrameDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]], augment: bool = False) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        return (
            _load_frame_tensor(s["path"], augment=self.augment),
            torch.tensor(s["cvs_y"], dtype=torch.float32),
            torch.tensor(s["cvs_w"], dtype=torch.float32),
            torch.tensor(s["anat_y"], dtype=torch.float32),
            torch.tensor(s["anat_mask"], dtype=torch.float32),
            torch.tensor(s["tool_y"], dtype=torch.float32),
            torch.tensor(s["tool_mask"], dtype=torch.float32),
        )


class PathDataset(Dataset):
    def __init__(self, paths: List[Path]) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return _load_frame_tensor(self.paths[idx], augment=False)


def _focal_bce_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, pos_weight: torch.Tensor, gamma: float = 1.5
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    focal = (1.0 - pt).clamp(min=1e-4) ** gamma
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    return focal * bce


def _collect_final_demo_samples() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Path]]]:
    clean_root = ROOT_DIR / "datasets_organized" / "final_demo" / "cleaned_frames"
    by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    case_dirs: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}

    for split in ("train", "val", "test"):
        sp_dir = clean_root / split
        if not sp_dir.exists():
            continue
        for cdir in sorted(sp_dir.iterdir()):
            meta_file = cdir / "metadata.json"
            if not meta_file.exists():
                continue
            case_dirs[split].append(cdir)
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            src = meta.get("source_dataset", "")
            for fr in meta["frames"]:
                fpath = cdir / fr["frame_file"]
                if src == "endoscapes2023_full":
                    cvs = fr["cvs"]
                    cvs_y = [float(cvs["c1"]), float(cvs["c2"]), float(cvs["c3"])]
                    is_kf = bool(cvs.get("is_ds_keyframe", False))
                    if split == "train" and (not is_kf) and (fr["sec_idx"] % 4 != 0):
                        continue
                    anat_y = [0.0] * 6
                    bboxes = fr.get("bboxes") or []
                    if is_kf or bboxes:
                        for b in bboxes:
                            cid = ANATOMY_IDX.get(b["category"])
                            if cid is not None:
                                anat_y[cid] = 1.0
                        anat_mask = 1.0
                    else:
                        anat_mask = 0.0
                    by_split[split].append(
                        {
                            "path": fpath,
                            "is_keyframe": is_kf,
                            "cvs_y": cvs_y,
                            "cvs_w": 2.0 if is_kf else 0.4,
                            "anat_y": anat_y,
                            "anat_mask": anat_mask,
                            "tool_y": [0.0] * len(CHOLEC80_TOOLS),
                            "tool_mask": 0.0,
                        }
                    )
                else:
                    tools_set = set(fr.get("tools") or [])
                    by_split[split].append(
                        {
                            "path": fpath,
                            "is_keyframe": True,
                            "cvs_y": [0.0, 0.0, 0.0],
                            "cvs_w": 0.0,
                            "anat_y": [
                                0.0,
                                0.0,
                                0.0,
                                1.0 if fr.get("has_cystic_duct") else 0.0,
                                1.0 if fr.get("has_gallbladder") else 0.0,
                                1.0 if tools_set else 0.0,
                            ],
                            "anat_mask": 1.0,
                            "tool_y": [1.0 if t in tools_set else 0.0 for t in CHOLEC80_TOOLS],
                            "tool_mask": 1.0,
                        }
                    )
    return by_split, case_dirs


@torch.no_grad()
def _eval_backbone_heads(
    model: ResNet50ToolEncoder,
    samples: List[Dict[str, Any]],
    device: torch.device,
    num_workers: int = 4,
) -> Dict[str, Any]:
    subset = [s for s in samples if s["is_keyframe"] or s["tool_mask"] > 0]
    ds = FinalDemoFrameDataset(subset, augment=False)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    cvs_preds, cvs_gts = [], []
    tool_preds, tool_gts = [], []
    anat_preds, anat_gts = [], []

    model.eval()
    for x, cvs_y, cvs_w, anat_y, anat_m, tool_y, tool_m in loader:
        x = x.to(device, memory_format=torch.channels_last, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            feats, t_logits = model(x)
            c_logits = model.forward_cvs(feats)
            a_logits = model.forward_anatomy(feats)

        c_sel = cvs_w > 0
        if c_sel.any():
            cvs_preds.append((torch.sigmoid(c_logits).cpu()[c_sel] >= 0.5).float())
            cvs_gts.append(cvs_y[c_sel])
        a_sel = anat_m > 0
        if a_sel.any():
            anat_preds.append((torch.sigmoid(a_logits).cpu()[a_sel] >= 0.5).float())
            anat_gts.append(anat_y[a_sel])
        t_sel = tool_m > 0
        if t_sel.any():
            tool_preds.append((torch.sigmoid(t_logits).cpu()[t_sel] >= 0.5).float())
            tool_gts.append(tool_y[t_sel])

    out: Dict[str, Any] = {}
    if cvs_preds:
        cp, cg = torch.cat(cvs_preds), torch.cat(cvs_gts)
        out["cvs_acc_pct"] = round(float((cp == cg).float().mean().item() * 100.0), 2)
        out["cvs_per_criterion_acc_pct"] = [round(v, 2) for v in ((cp == cg).float().mean(dim=0) * 100.0).tolist()]
        f1s = []
        for k in range(3):
            tp = float(((cp[:, k] == 1) & (cg[:, k] == 1)).sum())
            fp = float(((cp[:, k] == 1) & (cg[:, k] == 0)).sum())
            fn = float(((cp[:, k] == 0) & (cg[:, k] == 1)).sum())
            f1s.append(round((200.0 * tp) / max(1.0, 2 * tp + fp + fn), 2))
        out["cvs_per_criterion_f1_pct"] = f1s
        out["cvs_macro_f1_pct"] = round(sum(f1s) / 3.0, 2)
        out["cvs_eval_frames"] = int(cp.shape[0])
    if anat_preds:
        ap, ag = torch.cat(anat_preds), torch.cat(anat_gts)
        out["anatomy_acc_pct"] = round(float((ap == ag).float().mean().item() * 100.0), 2)
        out["anatomy_eval_frames"] = int(ap.shape[0])
    if tool_preds:
        tp_t, tg_t = torch.cat(tool_preds), torch.cat(tool_gts)
        out["cholecseg8k_grasper_acc_pct"] = round(float((tp_t[:, 0] == tg_t[:, 0]).float().mean().item() * 100.0), 2)
        out["cholecseg8k_hook_acc_pct"] = round(float((tp_t[:, 2] == tg_t[:, 2]).float().mean().item() * 100.0), 2)
        out["tool_eval_frames"] = int(tp_t.shape[0])
    return out


@torch.no_grad()
def _extract_paths_batched(
    model: ResNet50ToolEncoder, paths: List[Path], device: torch.device, num_workers: int
) -> torch.Tensor:
    ds = PathDataset(paths)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    feats_list = []
    model.eval()
    for bx in loader:
        bx = bx.to(device, memory_format=torch.channels_last, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            f, _ = model(bx)
        feats_list.append(f.float().cpu())
    return torch.cat(feats_list, dim=0)


@torch.no_grad()
def _embed_video_case(model: ResNet50ToolEncoder, video_path: Path, device: torch.device) -> torch.Tensor:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    step = max(1, int(round(fps)))
    tensors = []
    raw_i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if raw_i % step == 0:
            rgb = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (FRAME_WIDTH, FRAME_HEIGHT))
            norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            tensors.append(torch.from_numpy(norm).permute(2, 0, 1))
        raw_i += 1
    cap.release()
    feats_list = []
    for i in range(0, len(tensors), 128):
        bx = torch.stack(tensors[i : i + 128]).to(device, memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            f, _ = model(bx)
        feats_list.append(f.float())
    return torch.cat(feats_list, dim=0)


def _save_fp16_checkpoint(model: ResNet50ToolEncoder, tecno: TeCNOCausalTCN, num_stages: int, num_layers: int, f_maps: int) -> None:
    def _to_fp16(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in sd.items()}

    TECNO_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "convnext_small",
            "embed_dim": model.embed_dim,
            "num_phases": len(CHOLEC80_PHASES),
            "num_tools": len(CHOLEC80_TOOLS),
            "num_stages": num_stages,
            "num_layers": num_layers,
            "f_maps": f_maps,
            "backbone": _to_fp16(model.backbone.state_dict()),
            "tool_head": _to_fp16(model.tool_head.state_dict()),
            "cvs_head": _to_fp16(model.cvs_head.state_dict()),
            "anatomy_head": _to_fp16(model.anatomy_head.state_dict()),
            "tecno": _to_fp16(tecno.state_dict()),
        },
        TECNO_CHECKPOINT_PATH,
    )


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    cpu_n = os.cpu_count() or 8
    torch.set_num_threads(cpu_n)
    workers = 4  # Optimal for Windows without commit-limit pagefile pressure

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    print(f"Improving existing ConvNeXt-Small + TeCNO (Phases 2-4) | device={device} | workers={workers}", flush=True)

    by_split, case_dirs = _collect_final_demo_samples()
    ckpt = torch.load(TECNO_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model = ResNet50ToolEncoder(pretrained=False, arch=ckpt.get("arch", "convnext_small"))
    model.backbone.load_state_dict(ckpt["backbone"])
    model.tool_head.load_state_dict(ckpt["tool_head"])
    model.cvs_head.load_state_dict(ckpt["cvs_head"])
    model.anatomy_head.load_state_dict(ckpt["anatomy_head"])
    model = model.to(device, memory_format=torch.channels_last)

    # ------------------------------------------------------------------
    # Fast Stage A anti-overfitting refinement (top block features[7] + heads only)
    # ------------------------------------------------------------------
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.backbone.features[7].parameters():
        p.requires_grad = True
    for p in model.backbone.classifier.parameters():
        p.requires_grad = True

    train_ds = FinalDemoFrameDataset(by_split["train"], augment=True)
    # Single persistent_workers=False avoids double-spawning overhead during eval
    train_loader = DataLoader(
        train_ds,
        batch_size=64,
        shuffle=True,
        num_workers=workers,
        persistent_workers=False,
        prefetch_factor=3,
        pin_memory=(device.type == "cuda"),
    )

    cvs_pos = np.sum([s["cvs_y"] for s in by_split["train"] if s["cvs_w"] > 0], axis=0)
    cvs_tot = sum(1 for s in by_split["train"] if s["cvs_w"] > 0)
    cvs_pw = torch.tensor(np.clip((cvs_tot - cvs_pos) / np.maximum(1.0, cvs_pos), 1.0, 4.0), dtype=torch.float32, device=device)

    tool_pos = np.sum([s["tool_y"] for s in by_split["train"] if s["tool_mask"] > 0], axis=0)
    tool_tot = sum(1 for s in by_split["train"] if s["tool_mask"] > 0)
    tool_pw = torch.tensor(np.clip((tool_tot - tool_pos) / np.maximum(1.0, tool_pos), 1.0, 3.0), dtype=torch.float32, device=device)

    anat_crit = nn.BCEWithLogitsLoss(reduction="none")
    tool_crit = nn.BCEWithLogitsLoss(pos_weight=tool_pw, reduction="none")
    feat_drop = nn.Dropout(p=0.35)

    opt_a = torch.optim.AdamW(
        [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 4e-5},
            {"params": model.tool_head.parameters(), "lr": 3e-4},
            {"params": model.cvs_head.parameters(), "lr": 3e-4},
            {"params": model.anatomy_head.parameters(), "lr": 3e-4},
        ],
        weight_decay=3e-2,
    )
    epochs_a = 2
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=epochs_a)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_score = -1.0
    best_model_sd = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs_a + 1):
        t_ep = time.time()
        model.train()
        ep_loss = 0.0
        n_b = 0
        for x, cvs_y, cvs_w, anat_y, anat_m, tool_y, tool_m in train_loader:
            x = x.to(device, memory_format=torch.channels_last, non_blocking=True)
            cvs_y = cvs_y.to(device, non_blocking=True)
            cvs_w = cvs_w.to(device, non_blocking=True)
            anat_y = anat_y.to(device, non_blocking=True)
            anat_m = anat_m.to(device, non_blocking=True)
            tool_y = tool_y.to(device, non_blocking=True)
            tool_m = tool_m.to(device, non_blocking=True)

            opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                feats = model.backbone(x)
                f_reg = feat_drop(feats) + 0.03 * torch.randn_like(feats)
                c_logits = model.cvs_head(f_reg)
                a_logits = model.anatomy_head(f_reg)
                t_logits = model.tool_head(f_reg)

                loss = torch.tensor(0.0, device=device)
                if (cvs_w > 0).any():
                    lc = (_focal_bce_with_logits(c_logits, cvs_y, cvs_pw, gamma=1.5).mean(dim=1) * cvs_w).sum() / cvs_w.sum().clamp(min=1.0)
                    loss = loss + 1.4 * lc
                if (anat_m > 0).any():
                    la = (anat_crit(a_logits, anat_y).mean(dim=1) * anat_m).sum() / anat_m.sum().clamp(min=1.0)
                    loss = loss + 0.7 * la
                if (tool_m > 0).any():
                    lt = (tool_crit(t_logits, tool_y).mean(dim=1) * tool_m).sum() / tool_m.sum().clamp(min=1.0)
                    loss = loss + 1.1 * lt

            scaler.scale(loss).backward()
            scaler.step(opt_a)
            scaler.update()
            ep_loss += float(loss.item())
            n_b += 1

        sched_a.step()
        val_m = _eval_backbone_heads(model, by_split["val"], device, num_workers=workers)
        score = (
            0.50 * val_m.get("cvs_macro_f1_pct", 0.0)
            + 0.25 * val_m.get("anatomy_acc_pct", 0.0)
            + 0.25 * val_m.get("cholecseg8k_hook_acc_pct", 0.0)
        )
        print(
            f"  [Refine A Ep {ep}/{epochs_a} {time.time()-t_ep:.0f}s] loss={ep_loss/max(1,n_b):.4f} | "
            f"val_cvs_acc={val_m.get('cvs_acc_pct')}% val_cvs_f1={val_m.get('cvs_macro_f1_pct')}% "
            f"val_anat={val_m.get('anatomy_acc_pct')}% val_hook={val_m.get('cholecseg8k_hook_acc_pct')}%",
            flush=True,
        )
        if score > best_val_score:
            best_val_score = score
            best_model_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_sd)
    model.eval()

    # ------------------------------------------------------------------
    # Stage B: Batched multi-worker embedding extraction -> VRAM TeCNO + Heads
    # ------------------------------------------------------------------
    print("\n[Stage B] Extracting batched ConvNeXt-Small embeddings with multi-worker GPU pipeline...", flush=True)
    t_ext = time.time()

    # Collect keyframes + representative sequence frames cleanly across train/val/test
    flat_paths: List[Path] = []
    seq_specs: List[Tuple[str, str, int, int, np.ndarray, np.ndarray, bool]] = []
    for sp in ("train", "val", "test"):
        for cdir in case_dirs[sp]:
            meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
            src = meta.get("source_dataset", "")
            paths = [cdir / fr["frame_file"] for fr in meta["frames"]]
            s0 = len(flat_paths)
            flat_paths.extend(paths)
            if src == "endoscapes2023_full":
                cvs_y = np.array([[float(fr["cvs"]["c1"]), float(fr["cvs"]["c2"]), float(fr["cvs"]["c3"])] for fr in meta["frames"]], dtype=np.float32)
                cvs_w = np.array([2.0 if fr["cvs"].get("is_ds_keyframe") else 0.4 for fr in meta["frames"]], dtype=np.float32)
                seq_specs.append(("endo", sp, s0, len(flat_paths), cvs_y, cvs_w, False))
            else:
                ty = np.array([[1.0 if t in set(fr.get("tools") or []) else 0.0 for t in CHOLEC80_TOOLS] for fr in meta["frames"]], dtype=np.float32)
                seq_specs.append(("seg", sp, s0, len(flat_paths), ty, np.ones(len(paths), dtype=np.float32), True))

    all_feats = _extract_paths_batched(model, flat_paths, device, num_workers=workers)
    print(f"Extracted {len(flat_paths)} embeddings in {time.time()-t_ext:.1f}s", flush=True)

    seq_endo_train, seq_endo_val, seq_endo_test = [], [], []
    seg_tool_train, seg_tool_val = [], []
    endo_kf_train_f, endo_kf_train_y, endo_kf_train_w = [], [], []
    endo_kf_val_f, endo_kf_val_y = [], []

    for kind, sp, s0, s1, y_arr, w_arr, _ in seq_specs:
        f_dev = all_feats[s0:s1].to(device)
        if kind == "endo":
            py = torch.ones(f_dev.shape[0], dtype=torch.long, device=device)  # P2 Calot dissection
            if sp == "train":
                seq_endo_train.append((f_dev, py))
                mask = w_arr > 0
                endo_kf_train_f.append(f_dev[mask])
                endo_kf_train_y.append(torch.from_numpy(y_arr[mask]).to(device))
                endo_kf_train_w.append(torch.from_numpy(w_arr[mask]).to(device))
            elif sp == "val":
                seq_endo_val.append((f_dev, py))
                mask = w_arr > 1.0  # keyframes only
                if mask.any():
                    endo_kf_val_f.append(f_dev[mask])
                    endo_kf_val_y.append(torch.from_numpy(y_arr[mask]).to(device))
            else:
                seq_endo_test.append((f_dev, py))
        else:
            ty_t = torch.from_numpy(y_arr).to(device)
            if sp == "train":
                seg_tool_train.append((f_dev, ty_t))
            elif sp == "val":
                seg_tool_val.append((f_dev, ty_t))

    # Calibrate CVS head directly on frozen features in VRAM (5 seconds)
    kf_tr_x = torch.cat(endo_kf_train_f, dim=0)
    kf_tr_y = torch.cat(endo_kf_train_y, dim=0)
    kf_tr_w = torch.cat(endo_kf_train_w, dim=0)
    kf_va_x = torch.cat(endo_kf_val_f, dim=0)
    kf_va_y = torch.cat(endo_kf_val_y, dim=0)

    cvs_opt = torch.optim.AdamW(model.cvs_head.parameters(), lr=6e-4, weight_decay=4e-2)
    cvs_sched = torch.optim.lr_scheduler.CosineAnnealingLR(cvs_opt, T_max=80)
    best_cvs_f1 = -1.0
    best_cvs_sd = copy.deepcopy(model.cvs_head.state_dict())
    for ep in range(1, 81):
        model.cvs_head.train()
        perm = torch.randperm(kf_tr_x.shape[0], device=device)
        for i in range(0, perm.shape[0], 512):
            idx = perm[i : i + 512]
            bx = feat_drop(kf_tr_x[idx]) + 0.04 * torch.randn_like(kf_tr_x[idx])
            cvs_opt.zero_grad(set_to_none=True)
            loss_c = (_focal_bce_with_logits(model.cvs_head(bx), kf_tr_y[idx], cvs_pw, gamma=1.5).mean(dim=1) * kf_tr_w[idx]).sum() / kf_tr_w[idx].sum()
            loss_c.backward()
            cvs_opt.step()
        cvs_sched.step()
        model.cvs_head.eval()
        with torch.no_grad():
            vp = (torch.sigmoid(model.cvs_head(kf_va_x)) >= 0.5).float()
            f1s = []
            for k in range(3):
                tp = float(((vp[:, k] == 1) & (kf_va_y[:, k] == 1)).sum())
                fp = float(((vp[:, k] == 1) & (kf_va_y[:, k] == 0)).sum())
                fn = float(((vp[:, k] == 0) & (kf_va_y[:, k] == 1)).sum())
                f1s.append((200.0 * tp) / max(1.0, 2 * tp + fp + fn))
            mf1 = sum(f1s) / 3.0
            if mf1 > best_cvs_f1:
                best_cvs_f1 = mf1
                best_cvs_sd = copy.deepcopy(model.cvs_head.state_dict())
    model.cvs_head.load_state_dict(best_cvs_sd)
    print(f"  [CVS Head Calibrated] best_val_cvs_macro_f1={best_cvs_f1:.2f}%", flush=True)

    # Legacy P2/P3/P4 + Clipper sequences
    legacy_cases = [c for c in discover_cases() if c.dataset in ("endoscapes2023", "cholecseg8k")]
    seq_leg_train, seq_leg_val, seq_leg_test = [], [], []
    for idx, c in enumerate(legacy_cases):
        feats = _embed_video_case(model, c.video_path, device)
        n = min(feats.shape[0], len(c.phase_labels))
        py_t = torch.tensor(c.phase_labels[:n], dtype=torch.long, device=device)
        ty_t = torch.tensor(c.tool_labels[:n], dtype=torch.float32, device=device) if c.tool_labels else torch.zeros(n, 7, device=device)
        item = (feats[:n], py_t, ty_t, "endoscapes" in c.dataset)
        if c.split == "test":
            seq_leg_test.append(item)
        elif idx % 5 == 0:
            seq_leg_val.append(item)
        else:
            seq_leg_train.append(item)

    num_stages, num_layers, f_maps = 2, 5, 96
    tecno = TeCNOCausalTCN(
        in_dim=model.embed_dim,
        num_classes=len(CHOLEC80_PHASES),
        num_stages=num_stages,
        num_layers=num_layers,
        f_maps=f_maps,
    ).to(device)
    if (
        ckpt.get("num_stages") == num_stages
        and ckpt.get("num_layers") == num_layers
        and ckpt.get("f_maps") == f_maps
    ):
        tecno.load_state_dict(ckpt["tecno"])

    phase_w = torch.tensor([0.7, 1.0, 2.2, 1.8, 0.7, 0.7, 0.7], dtype=torch.float32, device=device)
    ce_phase = nn.CrossEntropyLoss(weight=phase_w, label_smoothing=0.05)
    tcn_opt = torch.optim.AdamW(
        [
            {"params": tecno.parameters(), "lr": 1.0e-3},
            {"params": model.tool_head.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-2,
    )
    epochs_b = 60
    tcn_sched = torch.optim.lr_scheduler.CosineAnnealingLR(tcn_opt, T_max=epochs_b)
    drop = nn.Dropout(p=0.25)

    def _tmse(lg: torch.Tensor) -> torch.Tensor:
        if lg.shape[0] < 2:
            return torch.tensor(0.0, device=lg.device)
        lp = F.log_softmax(lg, dim=-1)
        return torch.clamp((lp[1:] - lp[:-1]) ** 2, max=16.0).mean()

    best_val_phase = -1.0
    best_tecno_sd = copy.deepcopy(tecno.state_dict())
    best_val_tool = -1.0
    best_tool_sd = copy.deepcopy(model.tool_head.state_dict())

    for ep in range(1, epochs_b + 1):
        tecno.train()
        model.tool_head.train()

        # Train balanced: oversample legacy P2/P3/P4 + sample 25 Endoscapes P2 clips so P2/P3/P4 aren't drowned out
        for feats, py, ty, has_tools in seq_leg_train * 2:
            tcn_opt.zero_grad(set_to_none=True)
            aug = drop(feats) + 0.03 * torch.randn_like(feats)
            outs = tecno(aug.unsqueeze(0).permute(0, 2, 1))
            lgs = [o.squeeze(0).permute(1, 0) for o in outs]
            loss = sum(ce_phase(lg, py) + 0.12 * _tmse(lg) for lg in lgs) / len(lgs)
            if has_tools:
                loss = loss + 0.9 * tool_crit(model.tool_head(aug), ty).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tecno.parameters(), 2.0)
            tcn_opt.step()

        if seq_endo_train:
            e_idxs = np.random.choice(len(seq_endo_train), size=min(24, len(seq_endo_train)), replace=False)
            for ei in e_idxs:
                feats, py = seq_endo_train[int(ei)]
                tcn_opt.zero_grad(set_to_none=True)
                aug = drop(feats) + 0.03 * torch.randn_like(feats)
                outs = tecno(aug.unsqueeze(0).permute(0, 2, 1))
                lgs = [o.squeeze(0).permute(1, 0) for o in outs]
                lp = sum(ce_phase(lg, py) + 0.12 * _tmse(lg) for lg in lgs) / len(lgs)
                (0.4 * lp).backward()
                tcn_opt.step()

        for s_feats, s_ty in seg_tool_train:
            tcn_opt.zero_grad(set_to_none=True)
            aug = drop(s_feats) + 0.03 * torch.randn_like(s_feats)
            col_mask = torch.tensor([1, 0, 1, 0, 0, 0, 0], dtype=torch.float32, device=device)
            lt = (tool_crit(model.tool_head(aug), s_ty) * col_mask).sum() / col_mask.sum()
            lt.backward()
            tcn_opt.step()

        tcn_sched.step()

        tecno.eval()
        model.tool_head.eval()
        with torch.no_grad():
            leg_ok, leg_tot = 0, 0
            clip_tp = clip_fp = clip_fn = 0
            for feats, py, ty, has_tools in seq_leg_val:
                preds = tecno(feats.unsqueeze(0).permute(0, 2, 1))[-1].squeeze(0).permute(1, 0).argmax(dim=-1)
                leg_ok += int((preds == py).sum())
                leg_tot += int(py.numel())
                if has_tools:
                    tp_c = (torch.sigmoid(model.tool_head(feats))[:, 4] >= 0.5).long()
                    tg_c = ty[:, 4].long()
                    clip_tp += int(((tp_c == 1) & (tg_c == 1)).sum())
                    clip_fp += int(((tp_c == 1) & (tg_c == 0)).sum())
                    clip_fn += int(((tp_c == 0) & (tg_c == 1)).sum())
            leg_val_acc = 100.0 * leg_ok / max(1, leg_tot)
            val_clip_f1 = 200.0 * clip_tp / max(1, 2 * clip_tp + clip_fp + clip_fn)

            e_ok, e_tot = 0, 0
            for feats, py in seq_endo_val:
                preds = tecno(feats.unsqueeze(0).permute(0, 2, 1))[-1].squeeze(0).permute(1, 0).argmax(dim=-1)
                e_ok += int((preds == py).sum())
                e_tot += int(py.numel())
            endo_val_acc = 100.0 * e_ok / max(1, e_tot)

            hook_tp = hook_fp = hook_fn = 0
            for s_feats, s_ty in seg_tool_val:
                tp_h = (torch.sigmoid(model.tool_head(s_feats))[:, 2] >= 0.5).long()
                tg_h = s_ty[:, 2].long()
                hook_tp += int(((tp_h == 1) & (tg_h == 1)).sum())
                hook_fp += int(((tp_h == 1) & (tg_h == 0)).sum())
                hook_fn += int(((tp_h == 0) & (tg_h == 1)).sum())
            val_hook_f1 = 200.0 * hook_tp / max(1, 2 * hook_tp + hook_fp + hook_fn)

            val_phase_score = 0.65 * leg_val_acc + 0.35 * endo_val_acc
            val_tool_score = 0.5 * val_clip_f1 + 0.5 * val_hook_f1
            if val_phase_score >= best_val_phase:
                best_val_phase = val_phase_score
                best_tecno_sd = copy.deepcopy(tecno.state_dict())
            if val_tool_score >= best_val_tool:
                best_val_tool = val_tool_score
                best_tool_sd = copy.deepcopy(model.tool_head.state_dict())

            if ep in (1, 20, 40, 60):
                print(
                    f"  [Refine B Ep {ep:02d}/{epochs_b}] leg_val={leg_val_acc:.1f}% endo_val={endo_val_acc:.1f}% | "
                    f"val_hook_f1={val_hook_f1:.1f}% val_clip_f1={val_clip_f1:.1f}%",
                    flush=True,
                )

    tecno.load_state_dict(best_tecno_sd)
    model.tool_head.load_state_dict(best_tool_sd)
    tecno.eval()
    model.eval()

    # Final held-out test metrics
    with torch.no_grad():
        c_ok, c_tot = 0, 0
        for feats, py in seq_endo_test:
            preds = tecno(feats.unsqueeze(0).permute(0, 2, 1))[-1].squeeze(0).permute(1, 0).argmax(dim=-1)
            c_ok += int((preds == py).sum())
            c_tot += int(py.numel())
        l_ok, l_tot = 0, 0
        clip_tp = clip_fp = clip_fn = 0
        for feats, py, ty, has_tools in seq_leg_test:
            preds = tecno(feats.unsqueeze(0).permute(0, 2, 1))[-1].squeeze(0).permute(1, 0).argmax(dim=-1)
            l_ok += int((preds == py).sum())
            l_tot += int(py.numel())
            if has_tools:
                tp_b = (torch.sigmoid(model.tool_head(feats))[:, 4] >= 0.5).long()
                tg_b = ty[:, 4].long()
                clip_tp += int(((tp_b == 1) & (tg_b == 1)).sum())
                clip_fp += int(((tp_b == 1) & (tg_b == 0)).sum())
                clip_fn += int(((tp_b == 0) & (tg_b == 1)).sum())
        test_phase_acc = round(100.0 * c_ok / max(1, c_tot), 2)
        test_leg_acc = round(100.0 * l_ok / max(1, l_tot), 2)
        test_clip_f1 = round(200.0 * clip_tp / max(1, 2 * clip_tp + clip_fp + clip_fn), 2)
        test_head_metrics = _eval_backbone_heads(model, by_split["test"], device, num_workers=workers)

    _save_fp16_checkpoint(model, tecno, num_stages, num_layers, f_maps)
    sz_mb = round(os.path.getsize(TECNO_CHECKPOINT_PATH) / (1024 * 1024), 2)
    report = {
        "model_architecture": "ConvNeXt-Small (Regularized Focal + Multi-Task Heads) + Balanced TeCNO Causal MS-TCN (T-MSE)",
        "device": str(device),
        "checkpoint": "models/tecno_baseline.pt",
        "checkpoint_fp16_mib": sz_mb,
        "training_seconds": round(time.time() - t_start, 1),
        "final_demo_test_metrics": test_head_metrics,
        "final_demo_test_phase_acc_pct": test_phase_acc,
        "legacy_test_phase_acc_pct": test_leg_acc,
        "test_clipper_f1_pct": test_clip_f1,
    }
    (OUTPUTS_DIR / "final_demo_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== IMPROVED EXISTING MODEL COMPLETE ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
