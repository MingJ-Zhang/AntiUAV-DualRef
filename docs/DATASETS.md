# Dataset Preparation Guide

`AntiUAV-DualRef` evaluates on **TDUAV**, **ARGUS-VQA**, and **NPS-Drones**. Due to third-party dataset redistribution licenses, raw video archives are not stored in this repository.

## Expected Directory Layout

Set `DATA_ROOT` (default `./data`) to contain:

```text
${DATA_ROOT}/
├── protocol/
│   ├── tduav/
│   │   ├── source_manifest.json
│   │   ├── split.json
│   │   ├── supervision.json
│   │   └── test_reviewed.json
│   └── argus/
│       ├── source_manifest.json
│       ├── split.json
│       ├── train.jsonl
│       ├── dev.jsonl
│       └── test.jsonl
└── raw/
    ├── TDUAV/          # RGB/thermal videos + MOT ground-truth track files
    └── ARGUS-VQA/      # Synchronized visible.mp4 / infrared.mp4 + JSON tracks
```

## Source Manifest Format

- **TDUAV** entries specify `id`, `split`, `video`, and MOT-format `tracks` (`gt_XXX.txt`).
- **ARGUS-VQA** entries specify `id`, `split`, `visible_video`, `infrared_video`, `visible_tracks`, and `infrared_tracks` (`exist` and `gt_rect` keys).

See `src/dualref_vqa/data/tracks.py` for standalone track loaders.
