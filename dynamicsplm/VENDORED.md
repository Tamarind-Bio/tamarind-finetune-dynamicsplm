# Vendored DynamicsPLM subset

Upstream: https://github.com/kalifadan/DynamicsPLM, commit `778714a7ed52ef27496951defaf5b09ef93de3c7`
(MIT, `THIRD_PARTY_LICENSES/DynamicsPLM-MIT.txt`). Carried: the three task models (PPI, sequence classification,
sequence regression), their datasets, the LMDB base dataset, the Lightning model base, the foldseek helper and the
training entry (`scripts/training.py`, its `run()`). The built-in tool runs a fork of that commit; this tree is the
fork's version of each file, so every difference from upstream is listed here.

| File | Difference from upstream `778714a` |
|---|---|
| `dataset/dynamic_plm/dynamic_plm_regression_dataset.py` | `__getitem__` returns `(entry["name"], "unknown")` as `info` instead of `None`; the regression model unpacks `uniprot_id, protein_type = info[0]` when it writes test predictions. Fork patch. |
| `model/dynamic_plm/dynamic_plm_regression_model.py` | `initialize_metrics` keeps `MeanSquaredError` only: Spearman, R2 and Pearson need two samples and crash at batch size 1. Fork patch. |
| `dataset/lmdb_dataset.py` | The train DataLoader draws from a `WeightedRandomSampler` when `TAMARIND_SAMPLER_WEIGHTS_FILE` points at a weights file (class weighting "balanced"). The built-in applies this edit at run time; here it is applied in the file, with the same environment gate. |
| `utils/module_loader.py` | No `wandb` import (the wandb logger is not used; `logger: False`). |

Not vendored: the other tasks' models and datasets, `main.py`, benchmark configs and data, the `bin/` placeholder.
