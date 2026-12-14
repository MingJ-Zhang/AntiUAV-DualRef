# Benchmark Evaluation & Training Harness

This directory contains the reproducible training, caching, and scoring scripts used in the IEEE TAES experiments across **TDUAV** and **ARGUS-VQA**:

| Script | Responsibility |
| --- | --- |
| `prepare.py` | Build unified candidate pools, track caches, and paired evidence archives (`.npz`). |
| `vision_cache.py` | Pre-extract frozen VLM visual tokens (`.safetensors`) for fast ablation sweeps. |
| `protocol.py` / `argus_protocol.py` | Frozen train/dev/test split loaders and supervision item builders. |
| `model.py` | Qwen3.5 cached visual adapter and multimodal evidence fusion head. |
| `train.py` | Joint training and checkpoint ranking under fixed frame budgets (`8` vs. `16`/`24`/`32`). |
| `baseline.py` | Matched uniform-frame VLM baseline trainer and evaluator. |
| `score.py` / `argus_score.py` / `joint_score.py` | Official BLEU-1/4, METEOR, SPICE, VQA ACC, Motion ACC, ARGUS Answer/Rationale/SITREP, and DR-JA evaluators. |

See `docs/EXPERIMENTS.md` and `scripts/` for end-to-end launch commands.
