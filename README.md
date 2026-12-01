# Alpha — Phase-Aware Surgical Safety Checklist Assistant

**Team ID:** `26NGB20172` | **Team Name:** `Alpha` | **Domain:** Artificial Intelligence & Intelligent Systems  
**Focus Area:** Phase-aware safety-checklist assistance for laparoscopic cholecystectomy

## Overview
An offline, local-compute surgical safety assistant that connects 1 FPS laparoscopic video phase & tool recognition (ResNet-50 + TeCNO Causal TCN) to hospital-configurable JSON procedure packs:
- **CVS Gate (P2 Calot triangle dissection):** Displays the 3-point Critical View of Safety checklist until confirmed.
- **Clipper Safety Alert (P3 / Clipper tool):** High-visibility dismissible/overridable alert if a clipper is detected before CVS is confirmed.
- **Closure Count Reminder (P7 Gallbladder retraction):** Prompts instrument, needle, and sponge counts before closure.
- **CBD Origin Tracking:** Tracks 2D anatomical landmarks and surfaces tracking uncertainty when occluded.
- **Audit Event Store:** Timestamped SQLite + JSONL log of all phase transitions, alerts, confirmations, dismissals, and overrides.

## Architecture
- `backend/`: Python 3.14 + FastAPI + WebSocket + PyTorch (ResNet-50 + TeCNO Causal TCN) + OpenCV + SQLite/JSONL
- `frontend/`: React.js 18 + Vite OR Dashboard
- `procedure_packs/`: Hospital-editable JSON procedure rules (`laparoscopic_cholecystectomy.json`, `laparoscopic_hysterectomy.json`)
- `data/`: Cholec80 / HeiChole / Endoscapes2023 dataset adapters & generated sample cases

## Quick Start

### 1. Prepare Datasets & Train Baseline Model
```bash
cd backend
python scripts/prepare_datasets.py
python scripts/train_baseline.py
python scripts/evaluate_pipeline.py
```

### 2. Run Python Backend (FastAPI + WebSocket)
```bash
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Run React.js Frontend
```bash
cd frontend
npm install
npm run dev
```
*(If Node.js is not installed locally, the FastAPI backend also serves the React.js dashboard directly at `http://127.0.0.1:8000/`.)*
