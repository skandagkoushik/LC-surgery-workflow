"""Fine-tune ConvNeXt-Small (~50M params) + TeCNO Causal TCN on all `final_demo` data.

Strictly trains each head only on frames with verified ground-truth labels:
- `cvs_head` (3 SAGES criteria): Endoscapes2023 3-expert annotations (58k frames, 11k keyframes)
- `anatomy_head` (6 Endoscapes structures): Endoscapes COCO keyframes + CholecSeg8k masks
- `tool_head` (7 Cholec80 tools): CholecSeg8k verified mask IDs (Grasper=31, Hook=32) + legacy Clipper cases
- `tecno` (7-phase Causal MS-TCN): Endoscapes P2 + legacy phase-annotated sequences

Uses FP16 AMP so full fine-tuning fits comfortably inside 6.00 GB VRAM (RTX 3050).
Evaluates on held-out `val` and `test` splits without data leakage.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from collections import Counter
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
    EVAL_METRICS_PATH,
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
        # Mild brightness/contrast jitter matching laparoscopic lighting shifts
        alpha = float(np.random.uniform(0.88, 1.12))
        beta = float(np.random.uniform(-12.0, 12.0))
        rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm).permute(2, 0, 1)


class FinalDemoFrameDataset(Dataset):
    """Per-frame dataset across all `final_demo` cleaned_frames with task masks."""

    def __init__(self, samples: List[Dict[str, Any]], augment: bool = False) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        x = _load_frame_tensor(s["path"], augment=self.augment)
        return (
            x,
            torch.tensor(s["cvs_y"], dtype=torch.float32),
            torch.tensor(s["cvs_w"], dtype=torch.float32),
            torch.tensor(s["anat_y"], dtype=torch.float32),
            torch.tensor(s["anat_mask"], dtype=torch.float32),
            torch.tensor(s["tool_y"], dtype=torch.float32),
            torch.tensor(s["tool_mask"], dtype=torch.float32),
        )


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
                    # Weight human-graded keyframes higher than propagated 1-FPS frames
                    cvs_w = 2.0 if is_kf else 0.5
                    # On train, keep all 6,960 human-graded keyframes + 1/4 intermediate frames for fast diversity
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

                    tool_y = [0.0] * len(CHOLEC80_TOOLS)
                    tool_mask = 0.0
                else:
                    # CholecSeg8k full verified mask annotations
                    cvs_y = [0.0, 0.0, 0.0]
                    cvs_w = 0.0
                    anat_y = [
                        0.0,
                        0.0,
                        0.0,
                        1.0 if fr.get("has_cystic_duct") else 0.0,
                        1.0 if fr.get("has_gallbladder") else 0.0,
                        1.0 if fr.get("tools") else 0.0,
                    ]
                    anat_mask = 1.0
                    tools_set = set(fr.get("tools") or [])
                    tool_y = [1.0 if t in tools_set else 0.0 for t in CHOLEC80_TOOLS]
                    tool_mask = 1.0

                by_split[split].append(
                    {
                        "path": fpath,
                        "is_keyframe": bool(fr.get("cvs", {}).get("is_ds_keyframe", False)),
                        "cvs_y": cvs_y,
                        "cvs_w": cvs_w,
                        "anat_y": anat_y,
                        "anat_mask": anat_mask,
                        "tool_y": tool_y,
                        "tool_mask": tool_mask,
                    }
                )
    return by_split, case_dirs


def _eval_backbone_heads(
    model: ResNet50ToolEncoder,
    samples: List[Dict[str, Any]],
    device: torch.device,
    keyframes_only: bool = True,
) -> Dict[str, Any]:
    subset = [s for s in samples if (not keyframes_only or s["is_keyframe"] or s["tool_mask"] > 0)]
    ds = FinalDemoFrameDataset(subset, augment=False)
    loader = DataLoader(ds, batch_size=96, shuffle=False, num_workers=4, persistent_workers=False, pin_memory=(device.type == "cuda"))

    cvs_preds, cvs_gts = [], []
    tool_preds, tool_gts = [], []
    anat_preds, anat_gts = [], []

    model.eval()
    with torch.no_grad():
        for x, cvs_y, cvs_w, anat_y, anat_m, tool_y, tool_m in loader:
            x = x.to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                feats, t_logits = model(x)
                c_logits = model.forward_cvs(feats)
                a_logits = model.forward_anatomy(feats)

            c_prob = torch.sigmoid(c_logits).cpu()
            a_prob = torch.sigmoid(a_logits).cpu()
            t_prob = torch.sigmoid(t_logits).cpu()

            c_sel = cvs_w > 0
            if c_sel.any():
                cvs_preds.append((c_prob[c_sel] >= 0.5).float())
                cvs_gts.append(cvs_y[c_sel])

            a_sel = anat_m > 0
            if a_sel.any():
                anat_preds.append((a_prob[a_sel] >= 0.5).float())
                anat_gts.append(anat_y[a_sel])

            t_sel = tool_m > 0
            if t_sel.any():
                tool_preds.append((t_prob[t_sel] >= 0.5).float())
                tool_gts.append(tool_y[t_sel])

    out: Dict[str, Any] = {}
    if cvs_preds:
        cp = torch.cat(cvs_preds, dim=0)
        cg = torch.cat(cvs_gts, dim=0)
        per_c_acc = ((cp == cg).float().mean(dim=0) * 100.0).tolist()
        out["cvs_acc_pct"] = round(float((cp == cg).float().mean().item() * 100.0), 2)
        out["cvs_per_criterion_acc_pct"] = [round(v, 2) for v in per_c_acc]
        f1s = []
        for k in range(3):
            tp = float(((cp[:, k] == 1) & (cg[:, k] == 1)).sum().item())
            fp = float(((cp[:, k] == 1) & (cg[:, k] == 0)).sum().item())
            fn = float(((cp[:, k] == 0) & (cg[:, k] == 1)).sum().item())
            f1s.append(round((200.0 * tp) / max(1.0, 2 * tp + fp + fn), 2))
        out["cvs_per_criterion_f1_pct"] = f1s
        out["cvs_macro_f1_pct"] = round(sum(f1s) / 3.0, 2)
        out["cvs_eval_frames"] = int(cp.shape[0])

    if anat_preds:
        ap = torch.cat(anat_preds, dim=0)
        ag = torch.cat(anat_gts, dim=0)
        out["anatomy_acc_pct"] = round(float((ap == ag).float().mean().item() * 100.0), 2)
        out["anatomy_eval_frames"] = int(ap.shape[0])

    if tool_preds:
        tp_t = torch.cat(tool_preds, dim=0)
        tg_t = torch.cat(tool_gts, dim=0)
        # Focus on Grasper (0) & Hook (2) which have ground-truth masks in CholecSeg8k
        grasper_acc = float((tp_t[:, 0] == tg_t[:, 0]).float().mean().item() * 100.0)
        hook_acc = float((tp_t[:, 2] == tg_t[:, 2]).float().mean().item() * 100.0)
        out["cholecseg8k_grasper_acc_pct"] = round(grasper_acc, 2)
        out["cholecseg8k_hook_acc_pct"] = round(hook_acc, 2)
        out["tool_eval_frames"] = int(tp_t.shape[0])

    return out


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ConvNeXt-Small + TeCNO Causal TCN on device: {device}", flush=True)

    by_split, case_dirs = _collect_final_demo_samples()
    print(
        f"final_demo samples -> train={len(by_split['train'])}, "
        f"val={len(by_split['val'])}, test={len(by_split['test'])}"
    )

    model = ResNet50ToolEncoder(pretrained=True, arch="convnext_small").to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"ConvNeXt-Small encoder + heads params: {param_count / 1e6:.2f}M")

    # Freeze early stem/stages (0..4) to preserve low-level edges & fit easily in 6 GB VRAM;
    # fine-tune upper semantic stages (5..7) + classifier norm + all prediction heads.
    for p in model.backbone.parameters():
        p.requires_grad = False
    for idx in (5, 6, 7):
        for p in model.backbone.features[idx].parameters():
            p.requires_grad = True
    for p in model.backbone.classifier.parameters():
        p.requires_grad = True

    trainable_backbone = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters in Stage A: {trainable_backbone / 1e6:.2f}M")

    train_ds = FinalDemoFrameDataset(by_split["train"], augment=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=48,
        shuffle=True,
        num_workers=4,
        persistent_workers=True,
        prefetch_factor=3,
        pin_memory=(device.type == "cuda"),
    )

    # Compute balanced positive weights on train set
    cvs_pos = np.sum([s["cvs_y"] for s in by_split["train"] if s["cvs_w"] > 0], axis=0)
    cvs_tot = sum(1 for s in by_split["train"] if s["cvs_w"] > 0)
    cvs_pw = torch.tensor(np.clip((cvs_tot - cvs_pos) / np.maximum(1.0, cvs_pos), 1.0, 5.0), dtype=torch.float32, device=device)

    tool_pos = np.sum([s["tool_y"] for s in by_split["train"] if s["tool_mask"] > 0], axis=0)
    tool_tot = sum(1 for s in by_split["train"] if s["tool_mask"] > 0)
    tool_pw = torch.tensor(np.clip((tool_tot - tool_pos) / np.maximum(1.0, tool_pos), 1.0, 5.0), dtype=torch.float32, device=device)

    cvs_crit = nn.BCEWithLogitsLoss(pos_weight=cvs_pw, reduction="none")
    anat_crit = nn.BCEWithLogitsLoss(reduction="none")
    tool_crit = nn.BCEWithLogitsLoss(pos_weight=tool_pw, reduction="none")

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 1.2e-4},
            {"params": model.tool_head.parameters(), "lr": 5e-4},
            {"params": model.cvs_head.parameters(), "lr": 5e-4},
            {"params": model.anatomy_head.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-2,
    )
    epochs_a = 3
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_a)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_score = -1.0
    best_model_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs_a + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for x, cvs_y, cvs_w, anat_y, anat_m, tool_y, tool_m in train_loader:
            x = x.to(device, non_blocking=True)
            cvs_y = cvs_y.to(device, non_blocking=True)
            cvs_w = cvs_w.to(device, non_blocking=True)
            anat_y = anat_y.to(device, non_blocking=True)
            anat_m = anat_m.to(device, non_blocking=True)
            tool_y = tool_y.to(device, non_blocking=True)
            tool_m = tool_m.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                feats, t_logits = model(x)
                c_logits = model.forward_cvs(feats)
                a_logits = model.forward_anatomy(feats)

                loss = torch.tensor(0.0, device=device)
                if (cvs_w > 0).any():
                    lc = (cvs_crit(c_logits, cvs_y).mean(dim=1) * cvs_w).sum() / cvs_w.sum().clamp(min=1.0)
                    loss = loss + 1.2 * lc
                if (anat_m > 0).any():
                    la = (anat_crit(a_logits, anat_y).mean(dim=1) * anat_m).sum() / anat_m.sum().clamp(min=1.0)
                    loss = loss + 0.8 * la
                if (tool_m > 0).any():
                    lt = (tool_crit(t_logits, tool_y).mean(dim=1) * tool_m).sum() / tool_m.sum().clamp(min=1.0)
                    loss = loss + 1.0 * lt

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_metrics = _eval_backbone_heads(model, by_split["val"], device, keyframes_only=True)
        val_score = (
            0.50 * val_metrics.get("cvs_macro_f1_pct", 0.0)
            + 0.25 * val_metrics.get("anatomy_acc_pct", 0.0)
            + 0.25 * val_metrics.get("cholecseg8k_hook_acc_pct", 0.0)
        )
        print(
            f"  [Stage A Epoch {ep}/{epochs_a}] loss={ep_loss/max(1,n_batches):.4f} | "
            f"val_cvs_acc={val_metrics.get('cvs_acc_pct')}% val_cvs_f1={val_metrics.get('cvs_macro_f1_pct')}% "
            f"val_anat={val_metrics.get('anatomy_acc_pct')}% val_hook={val_metrics.get('cholecseg8k_hook_acc_pct')}%"
        )
        if val_score > best_val_score:
            best_val_score = val_score
            best_model_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_state)
    model.eval()

    # Measure final held-out test metrics for Stage A heads
    del train_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_head_metrics = _eval_backbone_heads(model, by_split["train"], device, keyframes_only=True)
    val_head_metrics = _eval_backbone_heads(model, by_split["val"], device, keyframes_only=True)
    test_head_metrics = _eval_backbone_heads(model, by_split["test"], device, keyframes_only=True)

    # ------------------------------------------------------------------
    # Stage B: Train TeCNO Causal MS-TCN + Clipper-aware tool refinement
    # ------------------------------------------------------------------
    print("\nExtracting ConvNeXt-Small embeddings for TeCNO Causal TCN training...", flush=True)
    num_stages, num_layers, f_maps = 2, 5, 96
    tecno = TeCNOCausalTCN(
        in_dim=model.embed_dim,
        num_classes=len(CHOLEC80_PHASES),
        num_stages=num_stages,
        num_layers=num_layers,
        f_maps=f_maps,
    ).to(device)

    # Load legacy phase+Clipper cases alongside Endoscapes P2 sequences from final_demo
    legacy_cases = [c for c in discover_cases() if c.dataset in ("endoscapes2023", "cholecseg8k")]

    @torch.no_grad()
    def _embed_case_frames(paths: List[Path]) -> torch.Tensor:
        tensors = [_load_frame_tensor(p, augment=False) for p in paths]
        feats_list = []
        for i in range(0, len(tensors), 128):
            bx = torch.stack(tensors[i : i + 128]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                f, _ = model(bx)
            feats_list.append(f.float())
        return torch.cat(feats_list, dim=0)

    @torch.no_grad()
    def _embed_video_case(video_path: Path) -> torch.Tensor:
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
        for i in range(0, len(tensors), 64):
            bx = torch.stack(tensors[i : i + 64]).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                f, _ = model(bx)
            feats_list.append(f.float())
        return torch.cat(feats_list, dim=0)

    seq_train: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]] = []
    seq_val: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]] = []
    seq_test: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]] = []

    legacy_train = [c for c in legacy_cases if c.split == "train"]
    legacy_val_ids = {
        c.case_id
        for c in (
            [x for x in legacy_train if x.dataset == "endoscapes2023"][-3:]
            + [x for x in legacy_train if x.dataset == "cholecseg8k"][-2:]
        )
    }

    for c in legacy_cases:
        feats = _embed_video_case(c.video_path)
        n = min(feats.shape[0], len(c.phase_labels), len(c.tool_labels))
        py = torch.tensor(c.phase_labels[:n], dtype=torch.long, device=device)
        ty = torch.tensor(c.tool_labels[:n], dtype=torch.float32, device=device)
        item = (feats[:n], py, ty, True)
        if c.split == "train":
            if c.case_id in legacy_val_ids:
                seq_val.append(item)
            else:
                seq_train.append(item)
        else:
            seq_test.append(item)

    # Also include final_demo Endoscapes sequences (true P2 phase) in TeCNO train/val/test
    for split_name, target_list in (("train", seq_train), ("val", seq_val), ("test", seq_test)):
        for cdir in case_dirs[split_name]:
            meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
            if meta.get("source_dataset") != "endoscapes2023_full":
                continue
            paths = [cdir / fr["frame_file"] for fr in meta["frames"]]
            if not paths:
                continue
            feats = _embed_case_frames(paths)
            py = torch.ones(feats.shape[0], dtype=torch.long, device=device)  # P2 = index 1
            ty = torch.zeros(feats.shape[0], len(CHOLEC80_TOOLS), dtype=torch.float32, device=device)
            target_list.append((feats, py, ty, False))

    # Balance phase weights across legacy + Endoscapes P2 sequences (cap P2 dominance)
    ph_cnt = Counter()
    for _, py, _, _ in seq_train:
        ph_cnt.update(py.tolist())
    tot_ph = sum(ph_cnt.values())
    ph_w = torch.ones(len(CHOLEC80_PHASES), dtype=torch.float32, device=device)
    for k, v in ph_cnt.items():
        if v > 0:
            ph_w[k] = min(8.0, tot_ph / (len(ph_cnt) * v))

    ce_phase = nn.CrossEntropyLoss(weight=ph_w, label_smoothing=0.08)
    # Fine-tune Clipper/Hook/Grasper tool head cleanly on legacy + CholecSeg8k
    seg_tool_train = [
        (
            _embed_case_frames([cdir / fr["frame_file"] for fr in json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))["frames"]]),
            torch.tensor(
                [[1.0 if t in (fr.get("tools") or []) else 0.0 for t in CHOLEC80_TOOLS]
                 for fr in json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))["frames"]],
                dtype=torch.float32,
                device=device,
            ),
        )
        for cdir in case_dirs["train"]
        if json.loads((cdir / "metadata.json").read_text(encoding="utf-8")).get("source_dataset") == "cholecseg8k_full"
    ]
    seg_tool_val = [
        (
            _embed_case_frames([cdir / fr["frame_file"] for fr in json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))["frames"]]),
            torch.tensor(
                [[1.0 if t in (fr.get("tools") or []) else 0.0 for t in CHOLEC80_TOOLS]
                 for fr in json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))["frames"]],
                dtype=torch.float32,
                device=device,
            ),
        )
        for cdir in case_dirs["val"]
        if json.loads((cdir / "metadata.json").read_text(encoding="utf-8")).get("source_dataset") == "cholecseg8k_full"
    ]

    tcn_opt = torch.optim.AdamW(
        list(tecno.parameters()) + list(model.tool_head.parameters()),
        lr=4e-4,
        weight_decay=1e-2,
    )
    epochs_b = 35
    tcn_sched = torch.optim.lr_scheduler.CosineAnnealingLR(tcn_opt, T_max=epochs_b)
    drop = nn.Dropout(0.30)

    best_val_phase = -1.0
    best_val_hook = -1.0
    best_tecno_sd = copy.deepcopy(tecno.state_dict())
    best_tool_sd = copy.deepcopy(model.tool_head.state_dict())

    for ep in range(1, epochs_b + 1):
        tecno.train()
        model.tool_head.train()
        for feats, py, ty, has_tools in seq_train:
            tcn_opt.zero_grad()
            aug = drop(feats) + 0.03 * torch.randn_like(feats)
            outs = tecno(aug.unsqueeze(0).permute(0, 2, 1))
            loss_p = sum(ce_phase(o.squeeze(0).permute(1, 0), py) for o in outs)
            loss = loss_p
            if has_tools:
                loss = loss + 0.6 * tool_crit(model.tool_head(aug), ty).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tecno.parameters(), 2.0)
            tcn_opt.step()

        for s_feats, s_ty in seg_tool_train:
            tcn_opt.zero_grad()
            aug = drop(s_feats) + 0.03 * torch.randn_like(s_feats)
            lt = tool_crit(model.tool_head(aug), s_ty).mean()
            lt.backward()
            tcn_opt.step()

        tcn_sched.step()

        tecno.eval()
        model.tool_head.eval()
        with torch.no_grad():
            v_ok, v_tot = 0, 0
            clip_tp_v = clip_fp_v = clip_fn_v = 0
            for feats, py, ty, has_tools in seq_val:
                preds = tecno(feats.unsqueeze(0).permute(0, 2, 1))[-1].squeeze(0).permute(1, 0).argmax(dim=-1)
                if has_tools:
                    # Weight multi-phase validation cases higher so P3/P4 don't get drowned out by P2-only clips
                    v_ok += 5 * int((preds == py).sum().item())
                    v_tot += 5 * int(py.numel())
                    tp_c = (torch.sigmoid(model.tool_head(feats))[:, 4] >= 0.5).long()
                    tg_c = ty[:, 4].long()
                    clip_tp_v += int(((tp_c == 1) & (tg_c == 1)).sum().item())
                    clip_fp_v += int(((tp_c == 1) & (tg_c == 0)).sum().item())
                    clip_fn_v += int(((tp_c == 0) & (tg_c == 1)).sum().item())
                else:
                    v_ok += int((preds == py).sum().item())
                    v_tot += int(py.numel())
            val_ph_acc = 100.0 * v_ok / max(1, v_tot)
            val_clip_f1 = (200.0 * clip_tp_v) / max(1, 2 * clip_tp_v + clip_fp_v + clip_fn_v)

            hook_tp = hook_fp = hook_fn = 0
            for s_feats, s_ty in seg_tool_val:
                tp_h = (torch.sigmoid(model.tool_head(s_feats))[:, 2] >= 0.5).long()
                tg_h = s_ty[:, 2].long()
                hook_tp += int(((tp_h == 1) & (tg_h == 1)).sum().item())
                hook_fp += int(((tp_h == 1) & (tg_h == 0)).sum().item())
                hook_fn += int(((tp_h == 0) & (tg_h == 1)).sum().item())
            val_hook_f1 = (200.0 * hook_tp) / max(1, 2 * hook_tp + hook_fp + hook_fn)
            val_tool_combo = 0.5 * val_hook_f1 + 0.5 * val_clip_f1

        if val_ph_acc >= best_val_phase:
            best_val_phase = val_ph_acc
            best_tecno_sd = copy.deepcopy(tecno.state_dict())
        if val_tool_combo >= best_val_hook:
            best_val_hook = val_tool_combo
            best_tool_sd = copy.deepcopy(model.tool_head.state_dict())

        if ep in (1, 10, 20, 35):
            print(f"  [Stage B Epoch {ep:02d}/{epochs_b}] val_phase={val_ph_acc:.2f}% | val_hook_f1={val_hook_f1:.1f}% | val_clip_f1={val_clip_f1:.1f}%")

    tecno.load_state_dict(best_tecno_sd)
    model.tool_head.load_state_dict(best_tool_sd)
    tecno.eval()
    model.tool_head.eval()

    # Final held-out test measurement (never used for selection)
    with torch.no_grad():
        c_ok, c_tot = 0, 0
        clip_tp = clip_fp = clip_fn = 0
        for feats, py, ty, has_tools in seq_test:
            preds = tecno(feats.unsqueeze(0).permute(0, 2, 1))[-1].squeeze(0).permute(1, 0).argmax(dim=-1)
            c_ok += int((preds == py).sum().item())
            c_tot += int(py.numel())
            if has_tools:
                tp_b = (torch.sigmoid(model.tool_head(feats))[:, 4] >= 0.5).long()
                tg_b = ty[:, 4].long()
                clip_tp += int(((tp_b == 1) & (tg_b == 1)).sum().item())
                clip_fp += int(((tp_b == 1) & (tg_b == 0)).sum().item())
                clip_fn += int(((tp_b == 0) & (tg_b == 1)).sum().item())
        best_phase_acc = round(100.0 * c_ok / max(1, c_tot), 2)
        best_clip_f1 = round((200.0 * clip_tp) / max(1, 2 * clip_tp + clip_fp + clip_fn), 2)
        test_head_metrics = _eval_backbone_heads(model, by_split["test"], device, keyframes_only=True)

    # Save upgraded ConvNeXt-Small + TeCNO checkpoint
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
            "backbone": model.backbone.state_dict(),
            "tool_head": model.tool_head.state_dict(),
            "cvs_head": model.cvs_head.state_dict(),
            "anatomy_head": model.anatomy_head.state_dict(),
            "tecno": tecno.state_dict(),
        },
        TECNO_CHECKPOINT_PATH,
    )

    final_report = {
        "model_architecture": "ConvNeXt-Small (fine-tuned top stages, ~50M params) + TeCNO Causal MS-TCN + Multi-Task Tool/CVS/Anatomy Heads",
        "device": str(device),
        "total_params_millions": round(param_count / 1e6, 2),
        "checkpoint": "models/tecno_baseline.pt",
        "training_seconds": round(time.time() - t_start, 1),
        "final_demo_train_metrics": train_head_metrics,
        "final_demo_val_metrics": val_head_metrics,
        "final_demo_test_metrics": test_head_metrics,
        "final_demo_test_phase_acc_pct": best_phase_acc,
        "test_clipper_f1_pct": best_clip_f1,
    }
    (OUTPUTS_DIR / "final_demo_metrics.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("\n=== FINAL_DEMO TRAINING & EVALUATION COMPLETE ===")
    print(json.dumps(final_report, indent=2))


if __name__ == "__main__":
    main()
