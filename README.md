# DualRef-VQA: Dual-Reference Disentanglement for Anti-UAV Video Understanding

<div align="center">

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/MingJ-Zhang/AntiUAV-DualRef/actions/workflows/ci.yml/badge.svg)](https://github.com/MingJ-Zhang/AntiUAV-DualRef/actions)

Official implementation of **"Breaking the Temporal Scaling Plateau in UAV Intent Understanding through Dual-Reference Disentanglement"**.

</div>

---

## Overview

Under active electro-optical / infrared (EO/IR) turret tracking, continuous camera panning couples camera ego-motion with small UAV displacement. A single maneuver can therefore point **rightward in the image plane** while retreating **leftward relative to a background building**. Simply scaling uniform frame sampling from 8 to 32 frames hits a structural scaling plateau because uniform sampling misses brief conflict intervals while standard autoregressive decoders conflate both coordinate frames and ignore temporal order.

**DualRef-VQA** resolves this bottleneck within a compact **8-frame budget** through two plug-and-play modules:

1. **Kinematic Conflict Anchoring (KCA)**: Divides a 24-frame candidate pool into 4 chronological blocks, estimates constrained 2D affine camera ego-motion via target-masked RANSAC (`1.5×` safety mask) with automatic RGB/IR fallback (`η_bg ≥ 0.45`), and selects one ordered pair per block prioritizing counter-direction reference conflicts (**Proposition 1: 100% conflict-pool recall**).
2. **Antisymmetric Reference Routing (ARR)**: Pools ordered endpoint differences `d_j = h_{b_j} - h_{a_j}`, passes them through a bias-free odd-symmetric MLP `W_2 tanh(W_1 d_j)`, routes separate image-plane (`img`) and background-relative (`rel`) readouts conditioned on the query (**Theorem 1: exact zero swap-logit discrepancy** `ℓ(b, a; r) = -ℓ(a, b; r)`), and injects 4 ordered directional prompt tokens before LoRA-adapted decoding.

<p align="center">
  <img src="assets/fig2_framework.png" width="96%" alt="DualRef-VQA Architecture"/>
</p>

<p align="center">
  <img src="assets/fig1_motivation.png" width="52%" alt="Dual-Reference Motivation"/>
</p>

---

## Main Results (8-Frame Budget)

| Backbone | Setting | TDUAV B-4 | TDUAV METEOR | TDUAV VQA | TDUAV Motion | TDUAV DR-JA | ARGUS Overall | ARGUS DR-JA |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-4B** | Base | 13.05 | 50.33 | 82.14 | 53.38 | 39.00 | 0.5312 | 44.00 |
| **Qwen3.5-4B** | **KCA + ARR** | **15.12** | **52.14** | **83.22** | **57.65** | **60.00** | **0.5353** | **59.00** |
| **InternVL3.5-8B** | Base | 11.55 | 47.32 | 80.72 | 55.68 | 41.00 | 0.5084 | 46.50 |
| **InternVL3.5-8B** | **KCA + ARR** | **13.78** | **49.45** | **82.05** | **59.84** | **61.50** | **0.5164** | **62.00** |
| **InternVideo3-8B** | Base | 10.25 | 46.95 | 80.18 | 54.62 | — | 0.5228 | — |
| **InternVideo3-8B** | **KCA + ARR** | **12.96** | **49.38** | **81.90** | **59.48** | — | **0.5318** | — |

---

## Installation

```bash
git clone https://github.com/MingJ-Zhang/AntiUAV-DualRef.git
cd AntiUAV-DualRef

conda create -n dualref python=3.10 -y
conda activate dualref
pip install -r requirements.txt
pip install -e .
```

## Quickstart & Self-Verification

Run unit tests (Proposition 1 block selection, Theorem 1 exact endpoint antisymmetry, synthetic moving-camera RANSAC conflict decomposition) and the built-in verification CLI without needing full benchmark video archives:

```bash
pytest -v tests/
dualref-verify
```

Example Python usage for KCA + ARR:

```python
import numpy as np
import torch
from dualref_vqa import KCAConfig, AntisymmetricReferenceRouter, kca_select_pairs, PairRecord

# 1. Kinematic Conflict Anchoring (4 pairs = 8 frames)
pairs = [
    PairRecord(a=i * 6 + 1, b=i * 6 + 4, dp_img=np.array([0.08, 0.0]), dp_rel=np.array([-0.06 if i == 1 else 0.03, 0.0]), inlier_ratio=0.9)
    for i in range(4)
]
kca_out = kca_select_pairs(pool_indices=list(range(24)), pair_records=pairs, total_frames=120, cfg=KCAConfig())

# 2. Antisymmetric Reference Routing
router = AntisymmetricReferenceRouter(endpoint_dim=2048, hidden_dim=128, llm_embed_dim=2048)
h_a = torch.randn(1, 4, 2048)
h_b = torch.randn(1, 4, 2048)
out = router(h_a, h_b, ref_is_rel=torch.tensor([True]))  # query asks relative to background
```

---

## Repository Structure

```text
AntiUAV-DualRef/
├── assets/                   # Architecture, motivation, and qualitative result figures
├── benchmarks/               # Full TDUAV / ARGUS-VQA preparation, training, and scoring harness
├── configs/                  # YAML hyperparameter presets (default, datasets, ablations)
├── docs/                     # Dataset preparation and experiment protocol documentation
├── scripts/                  # Launch scripts for caching, training, and diagnostics
├── src/dualref_vqa/
│   ├── kca/                  # Target-masked RANSAC registration, EO/IR fallback, 4-block selector
│   ├── arr/                  # Odd-symmetric MLP, reference router, masked BCE + joint loss
│   ├── models/               # Qwen3.5 cached visual token and motion evidence adapter
│   ├── data/                 # MOT (TDUAV) & JSON (ARGUS-VQA) track parsers
│   └── engine/               # Antisymmetry/coverage auditing and verification CLI
├── tests/                    # Pytest suite verifying geometric, mathematical, and gradient properties
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

See [docs/DATASETS.md](docs/DATASETS.md) and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for dataset setup and full benchmark reproduction instructions.

---

## Qualitative Examples

<p align="center">
  <img src="assets/fig8_qualitative.png" width="96%" alt="Qualitative Examples"/>
</p>

## Citation

```bibtex
@article{zhang2026dualref,
  title   = {Breaking the Temporal Scaling Plateau in UAV Intent Understanding through Dual-Reference Disentanglement},
  author  = {Zhang, Mingjie and Zhang, Xiangyin and Chen, Kai and Zhou, Yongxu},
  journal = {IEEE Transactions on Aerospace and Electronic Systems},
  year    = {2026}
}
```
