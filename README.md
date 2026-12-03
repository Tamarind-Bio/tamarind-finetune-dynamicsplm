# Dynamics-Aware Protein Property Prediction (DynamicsPLM)

Finetune DynamicsPLM on your own data on Tamarind, watch the validation curves live, compare runs in Experiments, and run the
trained model. Open source; fork it to change the training.

This is the Tamarind built-in `dynamicsplm-finetune` tool rebuilt as a custom finetuning tool so its runs report to the
Experiments page. The model, defaults and data preparation are the built-in's; the differences are listed below, and the two
that matter most are first: **how the BioEmu conformers are supplied**, and **the epoch cap**.

## What it trains

[DynamicsPLM](https://github.com/kalifadan/DynamicsPLM) fine-tunes SaProt-650M with a structure embedding that is weighted by
the 3Di structure-token distribution of K BioEmu conformers per protein. Two tasks (`taskType` input):

- `ppi`: two protein columns and a binary label (any two label values, e.g. 0/1 or no/yes).
- `property`: one sequence column and a label. A float label (or an integer label with more than 20 distinct values) is
  regression; anything else is classification over the distinct values.

### Input format

One CSV with a header row; you name the columns in the settings.

```csv
pair,protein_a,protein_b,interacts
p0,MKTAYIAKQRQISFVKSHFSRQ,MNIFEMLRIDEGLRLKIYKDTE,1
p1,MNIFEMLRIDEGLRLKIYKDTE,GSHMLEDPVDAFKTHRLQEEVY,0
```

(`taskType` = `ppi`, `proteinAColumn` = `protein_a`, `proteinBColumn` = `protein_b`, `labelColumn` = `interacts`). Sequence
property: `sequenceColumn` and `labelColumn`. An optional `splitColumn` holds `train`, `val` or `test` per row (each needs at
least one row) and overrides the two split fractions.

### Conformers (required: one of two)

The pod has no network, so BioEmu cannot fetch an MSA itself. Supply one of:

- **`conformerZip`** (recommended for more than a few proteins): a zip of the output folders of BioEmu jobs, one job per
  unique sequence in the CSV, run with *Number of Samples* equal to `conformers` (K). Only the `batch_*.npz` files are read;
  folders and names do not matter, a protein is matched by the sequence stored inside its npz. A flat zip of npz files also
  works, and so does a folder of one sequence's shards with a sub-folder of another's (each group is read on its own, never the other's files).
- **`msaFiles`**: one `.a3m` per unique sequence (matched by the file's first sequence). BioEmu then runs inside the job for
  each protein, which takes minutes per sequence on a GPU.

If both are given the zip is used.

## Settings

| Setting | Kind | Default | Meaning |
|---|---|---|---|
| `taskType` | input (dropdown) | `ppi` | `ppi` or `property` |
| `csvFile`, `labelColumn`, `proteinAColumn`, `proteinBColumn`, `sequenceColumn`, `splitColumn` | inputs | | see above |
| `conformerZip`, `msaFiles` | inputs (files) | | see above |
| `epochs` | hyperparameter (int, 1 to 20) | 20 | training epochs |
| `learningRate` | hyperparameter (float) | 2e-5 | AdamW learning rate (constant) |
| `conformers` | hyperparameter (int, min 1) | 10 | K, conformers per protein; also stored with the model |
| `validationSplit` | hyperparameter (float, 0 to 0.4) | 0 | held out for validation |
| `testSplit` | hyperparameter (float, 0 to 0.4) | 0 | held out for test (0: same size as validation) |
| `classWeighting` | hyperparameter (`off` / `balanced`) | `off` | `balanced` oversamples rarer classes (classification and PPI) |

Fixed, as in the built-in: seed 20000812, batch size 1 with gradient accumulation over 16, weight decay 0.01, fp16, two
validations per epoch, SaProt-650M base, foldseek for the 3Di tokens.

**`validationSplit` and `testSplit` decide which rows are validated and tested.** Runs with different values were scored on
different rows, so do not rank them against each other (the splits are seeded and stratified, so equal values give equal
splits). With `validationSplit` 0 and no split column, train, validation and test are the same rows and every `val/*` and
`test/*` number is measured on training data, as in the built-in; the run's `final/held_out` is 0 then.

## What it reports

- Live, per optimizer step (decimated to at most about 2,000 points): `train/loss` (and for classifiers `train/acc`),
  mean over the 16 samples of the step; `train/lr`; `epoch`. There is NO `train/auroc`: the PPI model computes one per
  micro-batch of a single sample, which is undefined (the built-in logged it nowhere), so it is not reported; `val/auroc`
  is computed over the whole validation pass and is.
- Live, twice per epoch: `val/loss`, and for classifiers `val/acc` (PPI also `val/auroc`).
  `val/loss` is the cross-entropy for PPI and classification and the mean squared error for regression.
- **Objective: `val/score`, max.** The three tasks select their checkpoint on different metrics, and the decorator takes one,
  so `val/score` is the metric the built-in selects its checkpoint on, oriented so that higher is better: `val/acc` for PPI
  and classification, `-val/loss` for regression. A checkpoint holding the complete model is recorded exactly when the
  built-in keeps a new `model.pth`, so the registered model is the one the built-in ships and the final test measures it.
  (The audit's PPI candidate was `val/auroc`; it is logged and plotted, but the built-in does not select on it, so ranking
  on it would register different weights.)
- Final, logged at the best checkpoint's step (so the model card carries them) and as a summary:
  PPI and classification `test/acc`, `test/auroc`, `test/auprc`, `test/precision`, `test/recall`, `test/f1` (binary only for
  the last four, as in the built-in); **regression `test/mse`, `test/mae`, `test/spearman`, `test/pearson`, `test/r2`**
  (computed from the test predictions: the built-in registered no metrics for regression).
- Datasets (`tm.log_dataset`): `train`, `validation`, `test`.

## Serving the model

`@tm.predictor`: inputs `csvFile`, the column names, `conformerZip` or `msaFiles` for the query sequences, optional
`conformers` (default: the K the model was trained with) and `labelColumn`. The task and class list come from the model
(`model.json`). Output `predictions.csv`: the built-in wrote a headerless tab-separated file; the columns it implied are now
named. PPI: `name_1, name_2, prob_0, prob_1, label`; classification: `name, prob_0 ... prob_{k-1}, label, predicted_class`;
regression: `name, protein_type, prediction, label`; every row also has `score` (PPI: `prob_1`, classification: the predicted
class's probability, regression: the prediction) and the input sequence(s). `label` is 0 unless you give a `labelColumn`; for a classifier it is the class's position in the model's class list (`label_classes` in `model.json`, as in the built-in), and `predicted_class` gives the predicted class by name.
Models trained by this tool only.

## Differences from the built-in Tamarind tool

- **BioEmu conformers come from a zip you upload (`conformerZip`)**, not from another job's output folder (`conformerFiles`).
  The custom-tool input vocabulary has no input that names another job's output folder. Download the BioEmu job outputs, zip
  them, upload. Matching by the sequence inside each npz is unchanged.
- **The MSA input is called `msaFiles`, not `a3mFiles`** (training and prediction). `a3mFiles` is a name the platform reserves for every custom tool: a job that carries it goes
  through the platform's own MSA staging (`stage_custom_msas`), which needs a `sequence` setting to match the files to, and a training or prediction job of this tool has
  none, so it refuses the job before the tool starts (found on staging for the boltz-affinity tool, 2026-12-03). The files are matched by their query sequence as before.
- **Epochs are capped at 20** (the default; the form had no cap). The built-in had no time limit and its own notes put a
  ~10,000-row PPI run (20 epochs) under a day and a ~42,000-row run at about 70 hours; a custom tool is limited to 24 hours.
  Extrapolating those two numbers, a 20-epoch run fits in 24 hours for roughly 14,000 rows or fewer; for larger tables lower
  `epochs` (about 24 hours / (0.083 hours x rows / 1000) epochs). These numbers come from a code comment, not a measurement.
- **Memory 48Gi** (train and serve). The built-in used 24Gi, or 90Gi when the table has 20,000 rows or more (a rule a custom tool cannot
  express). On the platform's EKS pods a 24Gi run of the 12-pair test table, finished training and was killed after the final test ("Out of memory: the
  tool used more memory than 24Gi", exit 137, staging job dplm-sweep-11), so the declared size is 48Gi; that is the next size the platform offers, not a measured
  need. In the built-in, 42,000-row runs were OOM-killed at 24Gi near the end of 20 epochs: for such a table pick a larger size in the run's resource settings if
  your platform offers them.
- **No epoch checkpoints and no resume.** The built-in could resume a restarted job from `last.ckpt` and saved LMDBs (only at
  48 GiB or more); the SDK has no equivalent, so a restarted job starts over.
- **Predictor output has named columns** (see above) instead of a headerless TSV, plus `score`; the optional `metrics.json`
  the built-in wrote when `labelColumn` matched is not produced.
- **No PPI embedding export.** The built-in wrote `dynamicsplm_per_protein_embeddings.npz` and
  `dynamicsplm_per_pair_embeddings.npz` after a PPI run; they are not part of the model and are not ported.
- **The `task` input is called `taskType`.** A custom tool that serves its models cannot have a setting named `task` (nor `model`, `modelId`, `baseModel` or `trainingJob`): the platform reads a submit that sets one as attaching a finetuned model. Same dropdown, same options.
- **A split column that leaves a class out of the train rows is refused up front** (before any conformer work), instead of training a classifier that
  never saw that class and still reporting held-out metrics.
- **A label column with a single class is refused up front** (before any conformer work), instead of failing after the conformer
  pre-pass (property) or training on a one-class set (PPI).
- **A best validation value of exactly 0 is kept as the best.** The vendored `check_save_condition` treated 0.0 as "no best yet", so the
  next validation overwrote `model.pth` even with a worse value, while the registered checkpoint (and the step the final scores are
  logged at) stayed with the earlier one and the final test described other weights. It now tests `is not None`. Any other run is
  untouched; whether an exact 0.0 occurs in practice was not measured (a zero MSE needs bit-exact predictions; a zero accuracy is
  easiest on a tiny validation set).
- **An uploaded conformer zip cannot run commands.** The vendored `utils/foldseek_util.py` (the fork's file, so the built-in's code too, and
  upstream's) ran Foldseek through `os.system` with the PDB path in a command string, and that path carries the file name of a shard in
  your zip: a name such as `batch_$(...).npz` was executed by the shell. In the built-in the shard names came from BioEmu jobs on the
  platform; with an uploaded zip they are yours, so this is a fix to a vendored defect that the upload makes reachable. Foldseek is
  now run with an argument list (no shell, `dynamicsplm/VENDORED.md`), and the zip's member names are reduced to `[A-Za-z0-9._-]`
  when extracted (`my job (1)/batch_0.npz` becomes `my_job__1_/batch_0.npz`; a name with a `..` part is refused). Nothing else changes.
- **Each trainer run starts from an empty `test_predictions.csv`.** The vendored trainer opens that file in append mode, so a work folder
  reused between two runs (`DPLM_WORKDIR`) made the second run return the first run's rows as well (or fail the row-count check).
  The file is removed before the trainer starts, for training and for serving. The same goes for the staged conformers and MSAs (read
  with a recursive glob, so a leftover file from an earlier request could stand in for a sequence this request did not supply) and
  for an LMDB path written twice: each is emptied or replaced first.
- **The single-GPU trainer runs without a process group.** Upstream's trainer always builds a DDP strategy, even for one GPU. On the platform's EKS pods the
  rendezvous it needs did not work: NCCL's bootstrap died at the first collective ("Net : Connect to <address> failed : Software caused connection abort", on the
  pod's address and on 127.0.0.1), and a gloo group on 127.0.0.1 never connected its c10d store ("failed to connect ... errno: 110 - Connection timed out").
  The generated config now has an empty `strategy` block, `utils/module_loader.py` then builds no strategy, and the models' `dist` uses are made safe for that
  (`dynamicsplm/VENDORED.md`). One device has nothing to synchronise, so training is the same computation.
- **LMDB files are mapped at their real size.** On the platform's sandbox a mapped file is charged to memory at its full map size, so the 10 TB read map and the
  10 GiB write maps could get the job killed. The writers start a 64 MiB map and double it when LMDB reports it full; the readers map the size of `data.mdb`
  (`dynamicsplm/VENDORED.md`). The rows written are the same.
- **A column setting the task needs but the form leaves optional is required, with a message.** The protein columns (PPI), the sequence
  column (property) and, for training, the label column are optional in the form only because which ones apply depends on the task; a
  submission that left one out was read with the label alone and failed later on a missing column. It now names the empty setting(s) up
  front, in training and in a prediction (a prediction does not need a label column).
- **A column you did not select that is called `label`, `split`, `sequence`, `sequence_a` or `sequence_b` no longer breaks a run.** The selected
  columns are renamed to those names; an extra column that already had one made two columns of that name (the training frame failed
  on it, and a query could read the wrong one). Now the selected column always wins and the other is set aside as `<name>.1` (the
  name the built-in's CSV round trip gave it when it came second). Every column you choose takes part in that one rename (`labelColumn`, `splitColumn`, the protein or sequence columns; the list of them is `COLUMN_FIELDS` in `dplm_run.py`, which a test checks against `config.json` and the predictor's inputs): a label or split column that is itself called `sequence`, `sequence_a`, `sequence_b`, `label` or `split` keeps its data, and the protein columns keep theirs. One column selected for two roles is refused with a message in training; in a query, a `labelColumn` that is also a protein column simply gives predictions without labels.
- **A query column called `label` that you did not pick as `labelColumn` is ignored.** The built-in's LMDB writer read any column of
  that name as the ground truth (and renaming your chosen column onto it made two), so the query could crash on values that are not
  classes or numbers, or report the unrelated column as the true label. `label` now only ever holds what `labelColumn` names, or 0.
- **A regression model carries a numeric `labelColumn` into `label`.** The built-in said the label column was "not supported for this
  model", ignored it and wrote the placeholder 0 for every row, which reads like a true target of 0. Now, when every row of the
  column is a finite number, `label` holds those numbers exactly as given; otherwise the run says so and `label` stays 0.
  Classification and PPI are unchanged. Nothing about training or the predictions themselves changes.
- Inputs: a CSV file input plus text inputs for the column names (custom tools have no column picker). `conformerFiles`
  became `conformerZip` (above).
- Images: public base, SaProt-650M and BioEmu weights baked at pinned revisions, foldseek pinned to release 10-941cd33 (the
  latest release when the built-in image was built; the built-in downloaded "latest"). The trainer runs in this process
  instead of a subprocess.

Known upstream behaviour kept: BioEmu's `pos` arrays are in nanometres and are written into the PDB coordinate columns (angstroms) as they
are (`dplm_data.npz_to_pdb`, the same code as the built-in's and upstream's), so foldseek computes the 3Di tokens, and from them the dynamics
features, on structures 10 times smaller than the real ones; measured on a 40-residue helix, 32 of 40 tokens differ from those of the
same structure in angstroms. Training and serving use the same convention. With your own `splitColumn` the checks need a row in each of train, val and test and every class in train, not in val or test (as in the built-in): a binary PPI split whose validation or test rows hold one class is accepted, `val/auroc` is then undefined, and the helper that computes the final test scores (`dplm_data.py`, the built-in's `_binary_auroc`) reports a fixed 0.5 for `test/auroc` when a class is absent; read it with the class counts of your test rows. The optimizer is built before the structure-embedding layer replaces the word embeddings, so that
layer's table (`SHPEmbeddingLayer`, initialised from SaProt's embeddings) is never updated by training; constant learning
rate, batch size 1, a checkpoint rule on validation accuracy, regression trained with fp16 and only `MeanSquaredError` as a training-time metric, one validation set that picks the model.

## Upstream and licences

- Code: [kalifadan/DynamicsPLM](https://github.com/kalifadan/DynamicsPLM) @ `778714a7ed52ef27496951defaf5b09ef93de3c7`, MIT.
  The vendored subset and the fork's patches: [`dynamicsplm/VENDORED.md`](dynamicsplm/VENDORED.md); licence text in
  `THIRD_PARTY_LICENSES/`.
- Weights: [westlake-repl/SaProt_650M_AF2](https://huggingface.co/westlake-repl/SaProt_650M_AF2) (`mit`);
  [microsoft/bioemu](https://huggingface.co/microsoft/bioemu) (`mit`); AlphaFold2 parameters (CC BY 4.0, used by BioEmu).
- Programs: BioEmu 1.3.1 (MIT); foldseek 10-941cd33 (GPL-3.0, run as a separate program, not linked).

## Develop locally (CPU, no Docker)

```bash
# unit tests: no torch, no weights
uv run --python 3.12 --with pytest --with numpy --with pandas --with scipy --with pyyaml --with easydict \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
  pytest tests/test_unit.py -q

# the real path on CPU: Python 3.10 with the Dockerfile's trainer pins (torch 1.13.1, pytorch-lightning 1.8.4, ...),
# a SaProt base directory (the 35M model works) and a foldseek executable; skipped when they are absent
DPLM_BASE_DIR=/path/to/SaProt_35M_AF2 FOLDSEEK_BIN=/path/to/foldseek pytest tests/test_smoke_cpu.py -q
```

`DPLM_ACCELERATOR`, `DPLM_PRECISION` and `DPLM_NUM_WORKERS` exist for that smoke test only; the platform uses `gpu`, 16 and 4.
`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
