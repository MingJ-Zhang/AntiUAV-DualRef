# Experiment & Diagnostic Protocol

## 1. Quick Structural Verification (No Dataset Required)

```bash
pytest -v tests/
python -m dualref_vqa.engine.cli
```

This checks:
- Exact Theorem 1 endpoint-reversal antisymmetry (`router_swap_logit_error == 0.0`, `head_swap_logit_error == 0.0`).
- Proposition 1 conflict-pair priority over non-conflict pairs within each temporal block (`kca_conflict_pool_coverage == 1.0`).
- Synthetic moving-camera RANSAC affine registration (`c == 1` when camera panning exceeds target image displacement).

## 2. Full Benchmark Training & Evaluation

1. Extract 8-frame and 24-frame evidence caches:
   ```bash
   bash scripts/prepare_data.sh tduav 8
   bash scripts/prepare_data.sh tduav 24
   ```
2. Train DualRef-VQA (`KCA + ARR`) with LoRA:
   ```bash
   bash scripts/train_dualref.sh tduav full_paired
   ```
3. Score predictions via `benchmarks/score.py` (TDUAV) or `benchmarks/argus_score.py` (ARGUS-VQA).
