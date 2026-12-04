# Frozen training settings

Passed to `run_leakage.py` with `--config` (repeatable; flags on the command line win).
Sources and arguments: doc "Training parameters: sources and justification".

- `distill.json`: the student (distillation) step, identical for every architecture. Values from
  Cloud et al. (2025), Sec. 6.2 (5 epochs, 3 auxiliary logits, KL on aux logits) and their public
  MNIST code (Adam, lr 3e-4, batch 1024).
- `<arch>.json`: teacher learning rate and batch size per architecture, chosen in stage
  `05_teacher_grid` by the lowest mean teacher validation loss (3 seeds, labels Single and Retired),
  never by student or test results. Written by `jobs/select_teacher_config.py`, then frozen.
  `daypatch.json` also sets the masked-pretraining mask to 3 of 7 days (~40% as in PatchTST).
