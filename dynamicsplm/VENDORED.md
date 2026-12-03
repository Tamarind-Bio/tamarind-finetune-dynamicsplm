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
| `model/abstract_model.py` | `check_save_condition` tests `best_value is not None` instead of `best_value` being truthy. Upstream treated a best value of exactly 0.0 (a zero validation loss, or a zero accuracy) as unset, so the next validation overwrote the saved best model even when it was worse. NOT in the built-in; a Tamarind patch, because the SDK registers the best checkpoint by value while the trainer reloads `model.pth` for the final test, and the two must be the same weights. No effect unless a best value is exactly 0. |
| `dataset/lmdb_dataset.py` | The train DataLoader draws from a `WeightedRandomSampler` when `TAMARIND_SAMPLER_WEIGHTS_FILE` points at a weights file (class weighting "balanced"). The built-in applies this edit at run time; here it is applied in the file, with the same environment gate. Tamarind patch 2: `lmdb.open(path, lock=False, map_size=_10TB)` became `map_size=_map_size(path)`, the size of the database's `data.mdb` (at least 1 MiB; 1 GiB when the file cannot be read). On the platform's gVisor sandbox a mapped file is charged to memory at its full map size, so the 10 TB map left no memory free and got a sibling tool (saprot) killed on staging; the data file's size is all LMDB needs to read. The writers in `dplm_data.py` start a 64 MiB map and double it on `MapFullError` for the same reason (they were 10 GiB). |
| `utils/foldseek_util.py` | `get_struc_seq` and `transform_pdb_dir` run Foldseek with an argument list, `subprocess.run([...], check=True)` (the path made absolute), instead of building a string for the shell. Upstream's shell command evaluated `$(...)`, `;` and backticks in the PDB path, which carries the file name of an uploaded BioEmu shard (code execution from a conformer zip). The same code is in upstream `778714a`; the built-in runs that code (its fork's patch list does not touch this file; its own copy was not read). Tamarind security patch; behaviour on a well-formed path is unchanged, and a Foldseek failure now raises at the call (both callers already catch `Exception`) instead of surfacing later as a missing output file. |
| `utils/module_loader.py` | No `wandb` import (the wandb logger is not used; `logger: False`). |

Not vendored: the other tasks' models and datasets, `main.py`, benchmark configs and data, the `bin/` placeholder.
