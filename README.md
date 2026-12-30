# EVI-VLA Visual Evidence

Fresh single-camera Visual Language Model (VLM) evidence module for the EVI-VLA research project.

## Objective

Establish a verified, shortcut-free single-camera visual evidence pipeline on SynWTS before any model training or downstream fusion integration. This repository is completely separate from earlier V1/V2/V3 experiments.

## Single-Camera Evidence Responsibility

Each camera independently evaluates a single claim over a supplied time window:

> "This camera shows a pedestrian and vehicle in conflict during the supplied interval."

Outputs pair a camera-level stance (`supports`, `contradicts`, `not_visible`) with an incident type (`collision`, `near_miss`, `pedestrian_vehicle_conflict`, `no_incident`, or proposed extension `unknown`) and provenance recorded in a separate sidecar. Cross-camera voting belongs to downstream fusion, not to the single-camera module.

## Expected Dataset Location

The original raw SynWTS dataset must be placed read-only at:

```text
data/synwts/data/
├── videos/{train,val}/...
└── annotations/
    ├── caption/{train,val}/...
    ├── vqa/{train,val}/...
    └── bbox_annotated/{pedestrian,vehicle}/{train,val}/...
```

Raw data under `/data/` and generated outputs under `/outputs/` are excluded from Git tracking via `.gitignore`.

## Environment Setup

Stage 0 uses Python standard library only (no PyTorch, Transformers, or CUDA required). `ffprobe` / `ffmpeg` on `PATH` are used optionally for read-only media metadata and decoded timestamp verification.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe --version
```

Note: Python 3.11 is preferred when available; this environment currently runs Python 3.14.3 and uses standard-library code only.

## Stage 0 Audit Command

Run the read-only raw SynWTS audit (writes to a new numbered directory and refuses to overwrite existing output directories):

```powershell
.\.venv\Scripts\python.exe scripts/audit_synwts.py --raw data/synwts/data --out outputs/stage0/run_001
```

Run the automated synthetic test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the supplied reference tool unit tests (after extracting `EVI_VLA_V4_Tools.zip` to `tools/reference/EVI_VLA_V4_Tools/`):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tools/reference/EVI_VLA_V4_Tools -p "test_tools.py" -v
```

## Active Dataset Configuration (`v2.1`)

All active workflows must load splits through `configs/active_dataset.json` and `evi_vla.data.active_dataset.load_active_dataset()`.

- **Source index version**: `v1` (`outputs/stage1a/run_002/`)
- **Clean frame pack**: `outputs/stage1b/run_001/` (`4,029` windows, `32,232` RGB `448×252` JPEGs)
- **Active research split version**: `v2.1` (`outputs/stage2a3_final_splits/run_001/`, seed `42`, policy `configs/split_policy_v2_1.json`)
- **Retired custom splits**: v1 (`outputs/stage2a/run_001/`) and v2 (`outputs/stage2a2_grouped_splits/run_001/`) custom assignments and stale panels are rejected with no silent fallback.

Rebuild final research splits reproducibly from preserved source inputs:

```powershell
.\.venv\Scripts\python.exe scripts/build_grouped_splits_v2_1.py --out outputs/stage2a3_final_splits/run_002
```

## Current Implementation Status

- **Stage 0** — Raw SynWTS dataset audit (`outputs/stage0/run_001/`): Complete.
- **Stage 1A** — Versioned source index `v1` (`outputs/stage1a/run_002/`): Complete.
- **Stage 1B** — Clean frame extraction & visual integrity (`outputs/stage1b/run_001/`): Complete.
- **Stage 2A.1** — Forensic data leakage audit (`outputs/stage2a1_leakage_audit/run_001/`): Complete.
- **Stage 2A.3** — Final research splits `v2.1` (`outputs/stage2a3_final_splits/run_001/`, `configs/active_dataset.json`): Complete.
- No training, model inference, semantic label generation, or new review-panel generation has been performed.
