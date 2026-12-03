"""The dynamicsplm-finetune pipeline and its inference twin, ported from the built-in tool.

Ported from tamarind-utils (pin 902329d6fde8543587ff656785029af3b68cfbf8):
  run_scripts/run_dynamicsplm.py   finetune() 212-357 and inference() 375-489, _build_shp_map_for, _require_full_coverage,
                                   _seq_row_map, _canon_label, _inference_k
  get_inputs.py                    dynamicsplm_finetune() 40350-40467 (input checks), check_dynamicsplm_split_column
  utils.py                         read_label_csv
Left out on purpose (README, "Differences"): the epoch-checkpoint / resume machinery (md_checkpoints, last.ckpt), the
PPI embedding export, and the worker-side download of another job's BioEmu output folder.

Pipeline (training): CSV -> unique sequences -> per-sequence SHP tensors (from BioEmu conformers: uploaded ones, or BioEmu run
inline from uploaded a3m files) -> train/valid/test LMDBs -> per-job YAML -> the vendored upstream trainer, run IN this process.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import dplm_data as D

MAX_ZIP_BYTES = 40 * 1024 ** 3  # uncompressed, summed over members
MAX_ZIP_MEMBERS = 200_000


class InputError(ValueError):
    """A problem with the user's input (the built-in raised TamarindInputError / ValueError for these)."""


# --------------------------------------------------------------------------------------------- inputs

def read_label_csv(path: str | os.PathLike[str], required: list[str]):
    """utils.read_label_csv: tolerate a tab-delimited upload named .csv; fail with the columns found."""
    import pandas as pd

    parsed = {}
    for sep in (",", "\t"):
        try:
            df = pd.read_csv(path, sep=sep)
        except Exception:  # noqa: BLE001
            continue
        parsed[sep] = df
        if all(c in df.columns for c in required):
            return df
    best = max(parsed.values(), key=lambda d: len(d.columns)) if parsed else None
    found = ", ".join(str(c) for c in best.columns) if best is not None else "(unreadable)"
    missing = [c for c in required if best is None or c not in best.columns]
    raise InputError(
        f"Input CSV is missing required column(s): {', '.join(missing)}. Columns found: {found}. "
        "Make sure the column names match your settings and the file is comma- or tab-separated."
    )


# THE list of every form field that names a column of the user's CSV: field name -> (the canonical name the rest of the port
# reads the column under, the TrainParams attribute that holds it). Everything that renames or looks up a user-chosen
# column is fed from it (`chosen_columns`), `train.py` and `predictor.py` read their column fields from it, and
# tests/test_unit.py checks it against config.json and the predictor's declared inputs and runs the header matrix over every
# entry, so a column field added to the form without being added here fails a test instead of colliding in a run.
COLUMN_FIELDS = {
    "labelColumn": ("label", "label_column"),
    "proteinAColumn": ("sequence_a", "protein_a_column"),
    "proteinBColumn": ("sequence_b", "protein_b_column"),
    "sequenceColumn": ("sequence", "sequence_column"),
    "splitColumn": ("split", "split_column"),
}
# which canonical names each task reads, and which column fields the predictor declares (it has no split column)
TASK_COLUMNS = {"ppi": ("sequence_a", "sequence_b", "label", "split"), "property": ("sequence", "label", "split")}
PREDICT_COLUMN_FIELDS = ("labelColumn", "proteinAColumn", "proteinBColumn", "sequenceColumn")
# The columns every use of a task needs. The form marks the sequence fields optional only because WHICH of them apply depends on
# the task, so a submission can leave a needed one out; training also needs `label`, a prediction does not.
DATA_COLUMNS = {"ppi": ("sequence_a", "sequence_b"), "property": ("sequence",)}


def require_columns(task: str, headers: dict[str, str], *, label: bool) -> None:
    """Refuse a submission that leaves out a column field its task needs, with the field names, instead of reading the CSV
    with fewer columns and failing later on a missing canonical column. Driven by COLUMN_FIELDS."""
    needed = (*DATA_COLUMNS[task], *(("label",) if label else ()))
    missing = [field for field, (canonical, _) in COLUMN_FIELDS.items() if canonical in needed and not headers.get(field)]
    if missing:
        raise InputError(f"The {task} task needs the CSV header of each of these columns, and {', '.join(missing)} "
                         f"{'is' if len(missing) == 1 else 'are'} empty. Fill in the setting(s) with the column name(s) in your CSV.")


def chosen_columns(task: str, headers: dict[str, str]) -> dict[str, str]:
    """canonical name -> the header the user chose, for every column field of `headers` (form field -> header) that applies to
    `task` and was filled in. The only way a rename gets its roles."""
    return {canonical: headers[field] for field, (canonical, _) in COLUMN_FIELDS.items()
            if canonical in TASK_COLUMNS[task] and headers.get(field)}


def rename_selected(df, **roles: str):
    """Rename the columns the caller selected to the names the rest of the port reads: each keyword is a canonical name
    (`sequence_a`, `sequence_b`, `sequence`, `label`) and its value the CSV header selected for it.

    The one place every such rename goes through. Any OTHER column of the CSV that already carries a canonical name would sit
    beside the selected one under the same name, and `df["label"]` is then a two-column frame: the training frame failed on it
    and the query frame could read the wrong column. Such a column is set aside as `<name>.1` (the name the built-in's CSV
    round trip gave it when it came second) and carried along, so the selected column is always the one read. One header
    selected for two roles is refused. A simultaneous rename: a selected column that happens to carry another role's
    canonical name (a swap) is renamed, not set aside.
    """
    chosen: dict[str, str] = {}
    for canonical, column in roles.items():
        if column in chosen:
            raise InputError(
                f"The column '{column}' is selected for both {chosen[column]} and {canonical}; they must be different columns."
            )
        chosen[column] = canonical
    used = set(df.columns)
    aside: dict[str, str] = {}
    for column in df.columns:
        if column in chosen or column not in roles:
            continue
        n = 1
        while f"{column}.{n}" in used:
            n += 1
        aside[column] = f"{column}.{n}"
        used.add(aside[column])
        print(f"[dynamicsplm] Column '{column}' is not a selected column but has a name this tool reads: "
              f"renamed '{aside[column]}', not used as data.", flush=True)
    return df.rename(columns={**aside, **chosen})


def prepare_query_frame(csv_path, task: str, headers: dict[str, str]):
    """The query CSV of a prediction: required columns present, incomplete rows dropped, every column the user chose renamed
    to its canonical name (sequence_a/sequence_b or sequence, label, split) in ONE simultaneous rename. `headers` maps form
    field -> header. Returns (frame, label name): "label" when a label column was given, else "". One column chosen as
    both a protein column and the label gives predictions without labels (as before) rather than an error."""
    require_columns(task, headers, label=False)
    roles = chosen_columns(task, headers)
    data = [header for canonical, header in roles.items() if canonical not in ("label", "split")]
    if roles.get("label") in data:
        roles.pop("label")
    required = [header for canonical, header in roles.items() if canonical != "split"]
    df = read_label_csv(csv_path, required).dropna(subset=data)
    return rename_selected(df, **roles).reset_index(drop=True), ("label" if "label" in roles else "")


def check_split_column(df, split_column: str, column: str | None = None) -> dict[str, int]:
    """get_inputs.check_dynamicsplm_split_column. `split_column` is the user's header (for messages); `column` is the
    column of `df` that holds it (the canonical `split` after `prepare_training_frame`'s rename; the header itself if None)."""
    column = column or split_column
    if column not in df.columns:
        raise InputError(f"The split column '{split_column}' is not in the CSV. Columns found: "
                         f"{', '.join(str(c) for c in df.columns)}.")
    blank = df[column].isna() | (df[column].astype(str).str.strip() == "")
    if blank.any():
        raise InputError(f"The split column '{split_column}' has {int(blank.sum())} blank rows. "
                         "Every row needs a train, val or test label.")
    values = df[column].astype(str).str.strip().str.lower()
    counts = values.value_counts().to_dict()
    unknown = sorted(set(counts) - {"train", "val", "test"})
    if unknown:
        raise InputError(f"The split column '{split_column}' has values other than train, val and test: "
                         f"{', '.join(unknown[:10])}.")
    missing = [v for v in ("train", "val", "test") if counts.get(v, 0) == 0]
    if missing:
        raise InputError(f"The split column '{split_column}' needs at least one row in each of train, val and test. "
                         f"Missing: {', '.join(missing)}. Found: {sorted(counts) or 'none'}.")
    return {v: counts[v] for v in ("train", "val", "test")}


@dataclass
class TrainParams:
    task: str                      # "ppi" | "property"
    csv_path: Path
    label_column: str
    protein_a_column: str = ""
    protein_b_column: str = ""
    sequence_column: str = ""
    split_column: str = ""
    epochs: int = 20
    learning_rate: float = 2.0e-5
    conformers: int = 10
    validation_split: float = 0.0
    test_split: float = 0.0
    class_weighting: str = "off"
    conformer_zip: Path | None = None
    a3m_files: list[Path] = field(default_factory=list)


def training_headers(p: TrainParams) -> dict[str, str]:
    """form field -> the header the user chose, for every column field (COLUMN_FIELDS), read off the TrainParams."""
    return {field: getattr(p, attr) for field, (_, attr) in COLUMN_FIELDS.items()}


def split_training_frame(p: TrainParams, df, task_subtype: str):
    """(train, valid, test) frames: the user's own split column when given (canonical `split` in `df`), else the stratified
    fractions."""
    if p.split_column:
        return D.column_split(df, "split")
    return D.stratified_split(df, p.validation_split, task_subtype, test_frac=p.test_split)


def require_two_classes(values, label_column: str) -> None:
    """A classifier needs at least two distinct labels. With one, a property model gets a single output and fails after the
    conformer pre-pass, and a PPI model trains on a one-class set (a lone label "1" would be encoded as class 0)."""
    if len(values) < 2:
        raise InputError(
            f"The label column '{label_column}' has only one distinct value ({list(values)}); classification needs at least "
            "two classes. Check the column choice, or add rows of the other class."
        )


def require_split_train_covers_classes(df, classes, split_column: str, label_column: str, column: str | None = None) -> None:
    """With the user's own split column, the train rows must hold every class.

    `check_split_column` only needs each of train, val and test to have a row; a split that puts one class entirely in val or
    test passes it and would train a classifier that has never seen that class while still reporting held-out metrics. The
    fraction splits are stratified per class, so only this path needs the check. Raised before any conformer work.
    """
    train, _, _ = D.column_split(df, column or split_column)
    present = {str(v) for v in train["label"]}
    missing = [str(c) for c in classes if str(c) not in present]
    if missing:
        raise InputError(
            f"The rows the split column '{split_column}' assigns to train hold no example of class(es) {missing} of the label "
            f"column '{label_column}'. Every class needs rows in train, or the model cannot learn it."
        )


def prepare_training_frame(p: TrainParams):
    """get_inputs.dynamicsplm_finetune: read, drop incomplete rows, rename to sequence_a/_b/sequence + label."""
    if not p.split_column and p.test_split > 0 and p.validation_split <= 0:
        raise InputError("Test Split needs a Validation Split above 0. Set Validation Split, or leave Test Split at 0.")
    if p.task not in TASK_COLUMNS:
        raise InputError(f"Unknown task mode for dynamicsplm-finetune: '{p.task}'. Expected 'ppi' or 'property'.")
    # every column the user chose, in ONE simultaneous rename (see COLUMN_FIELDS): the split column included, so one that is
    # itself called `label` or `sequence_a` keeps its data and the data columns keep theirs
    require_columns(p.task, training_headers(p), label=True)
    roles = chosen_columns(p.task, training_headers(p))
    required = [header for canonical, header in roles.items() if canonical != "split"]
    df = read_label_csv(p.csv_path, required).dropna(subset=required)
    df = rename_selected(df, **roles)
    if p.task == "ppi":
        if p.split_column:
            check_split_column(df, p.split_column, "split")

        def _norm_label(v):
            try:
                f = float(v)
                return str(int(f)) if f == int(f) else str(f)
            except (TypeError, ValueError):
                return str(v).strip()

        df["label"] = df["label"].map(_norm_label)
        distinct = sorted(set(df["label"].tolist()))
        require_two_classes(distinct, p.label_column)
        if len(distinct) > 2:
            raise InputError(
                f"DynamicsPLM PPI finetune supports binary labels only (e.g. 0/1 = non-binder/binder), but the "
                f"'{p.label_column}' column has {len(distinct)} distinct values: {distinct[:10]}. Reduce the label "
                "column to two classes, or use the Sequence Property task for multi-class."
            )
        if p.split_column:
            require_split_train_covers_classes(df, distinct, p.split_column, p.label_column, "split")
    else:
        kind, classes = D.detect_label_schema(df["label"])
        if kind == "classification":
            require_two_classes(classes, p.label_column)
        if p.split_column:
            check_split_column(df, p.split_column, "split")
            if kind == "classification":
                require_split_train_covers_classes(df, classes, p.split_column, p.label_column, "split")
    return df.reset_index(drop=True)


def fresh_dir(path: Path) -> Path:
    """An EMPTY directory at `path`. Whatever an earlier request left there (a work folder reused through DPLM_WORKDIR) is
    removed: the staged conformers and MSAs are globbed recursively, so a leftover file would be read as this request's
    input and could stand in for a sequence the caller did not supply."""
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")


def safe_member_parts(name: str) -> tuple[str, ...]:
    """The path of a zip member as folders and a file name made only of [A-Za-z0-9._-]. Anything else in a part becomes "_";
    a name that is not a plain relative path (a `..` part, an absolute path, a NUL) is refused. The upload's file names end up
    in the paths of the PDB files Foldseek reads, so they must never carry what a shell or an option parser would act on
    (the Foldseek call itself no longer uses a shell, see dynamicsplm/VENDORED.md; this is the second guard)."""
    parts = name.split("/")
    if name.startswith("/") or ".." in parts or "\x00" in name:
        raise InputError(f"The conformer zip holds a member name that is not a plain relative path: {name!r}")
    return tuple(_UNSAFE_NAME_CHARS.sub("_", part) for part in parts if part not in ("", "."))


def extract_conformer_zip(zip_path: Path, dest: Path) -> list[Path]:
    """Unpack an uploaded zip of BioEmu outputs and return the folders that hold batch_*.npz.

    Replaces the built-in's `conformerFiles` (the S3 output folder of another job, which the worker fetched): the
    user uploads one zip instead. Layouts accepted: one folder per BioEmu job, or all the batch_*.npz in one flat
    folder (they are then grouped by the sequence each npz carries). Members that would land outside `dest` are refused.
    """
    fresh_dir(dest)
    total = 0
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        if len(members) > MAX_ZIP_MEMBERS:
            raise InputError(f"The conformer zip has {len(members)} members; the limit is {MAX_ZIP_MEMBERS}.")
        root = dest.resolve()
        for info in members:
            total += info.file_size
            if total > MAX_ZIP_BYTES:
                raise InputError("The conformer zip is larger than 40 GiB uncompressed.")
            target = (dest / info.filename).resolve()
            if root != target and root not in target.parents:
                raise InputError(f"The conformer zip holds a path outside the archive: {info.filename!r}")
        for info in members:
            if info.is_dir() or not Path(info.filename).name.startswith("batch_") or not info.filename.endswith(".npz"):
                continue  # only the npz shards are read; everything else in the zip is ignored
            target = dest.joinpath(*safe_member_parts(info.filename))
            n = 0
            while target.exists():  # two names that become the same safe name must not overwrite each other
                n += 1
                target = target.with_name(f"{target.stem}_{n}.npz")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as source, open(target, "wb") as sink:
                shutil.copyfileobj(source, sink)
    npz = sorted(dest.glob("**/batch_*.npz"))
    if not npz:
        raise InputError("No BioEmu conformer outputs (batch_*.npz) in the zip. Zip the output folder of each BioEmu job.")
    return group_npz_dirs(npz, dest)


def group_npz_dirs(npz: list[Path], dest: Path) -> list[Path]:
    """One ISOLATED folder per (folder, query sequence), for build_conformer_map (which reads the first npz of each folder).

    The npz files are grouped by the folder they were extracted to and, inside a folder that mixes sequences (a flat zip), by the
    sequence each npz carries. Every group is then linked into a folder of its own, numbered in the order of the sorted paths
    (deterministic), in a fresh sibling of `dest` (`<dest>_by_sequence`): an archive member can only land under `dest`, so no
    member can name, collide with or overwrite a group folder (a member called `_by_sequence/00000/batch_0.npz` did when the
    groups lived inside `dest`). The readers (parse_npz_query, _shp_tensor_from_npz_dir) glob `**/batch_*.npz`, so returning the
    extracted folders themselves would let a folder that holds one sequence's shards and a sub-folder that holds another's
    overlap: the parent's group would read the child's shards as its own conformers. The extracted tree is left as it is; the
    group folders hold hard links to its files (a copy where the filesystem refuses a link), so no space is used twice. The
    sibling sits in the same work folder as `dest`, so it goes with the run.
    """
    import numpy as np

    by_dir: dict[Path, list[Path]] = {}
    for f in npz:
        by_dir.setdefault(f.parent, []).append(f)
    out: list[Path] = []
    stage_root = fresh_dir(dest.parent / f"{dest.name}_by_sequence")
    for folder, files in by_dir.items():
        seqs: dict[str, list[Path]] = {}
        for f in files:
            try:
                data = np.load(f, allow_pickle=False)  # untrusted upload: never unpickle
                key = D._coerce_sequence_to_1letter(data["sequence"]).replace("-", "").upper() if "sequence" in data else ""
            except Exception:  # noqa: BLE001
                key = ""
            seqs.setdefault(key, []).append(f)
        for _key, group in sorted(seqs.items()):
            target = stage_root / f"{len(out):05d}"
            target.mkdir(parents=True, exist_ok=True)
            for f in group:
                try:
                    os.link(f, target / f.name)
                except OSError:
                    shutil.copy2(f, target / f.name)
            out.append(target)
    return out


def stage_a3m(paths: list[Path], dest: Path) -> Path:
    """get_inputs._download_dynamicsplm_a3ms: one per-index subfolder each (basenames may collide)."""
    fresh_dir(dest)
    for i, path in enumerate(paths):
        folder = dest / str(i)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, folder / path.name)
    return dest


# --------------------------------------------------------------------------------------------- SHP maps

def seq_row_map(df, seq_cols) -> dict[str, str]:
    loc: dict[str, str] = {}
    for col in seq_cols:
        for i, seq in enumerate(df[col].tolist()):
            if isinstance(seq, str) and seq not in loc:
                loc[seq] = f"row {i + 1}"
    return loc


def require_full_coverage(shp_map: dict, unique_seqs: list[str], locations: dict[str, str] | None) -> None:
    missing = [s for s in unique_seqs if s not in shp_map]
    if not missing:
        return
    locations = locations or {}
    lines = [f"  - {locations.get(s) or f'sequence starting {s[:12]}...'} ({len(s)} residues)" for s in missing[:10]]
    more = f"\n  (and {len(missing) - 10} more)" if len(missing) > 10 else ""
    raise ValueError(
        f"{len(missing)} of {len(unique_seqs)} sequence(s) produced no usable conformers (BioEmu/foldseek yielded no "
        "valid structure frames), so they have no dynamics features. Re-run the BioEmu conformer job for these, or "
        "remove the rows that use them:\n" + "\n".join(lines) + more
    )


def build_shp_map_for(unique_seqs: list[str], k_conformers: int, label: str, work: Path, *,
                      conformer_dirs: list[Path] | None, a3m_dir: Path | None,
                      locations: dict[str, str] | None = None) -> dict[str, dict]:
    """Precomputed conformers take precedence over inline BioEmu (run_dynamicsplm._build_shp_map_for)."""
    shp_work = work / "bioemu_work"
    if conformer_dirs:
        conformer_map = D.build_conformer_map(unique_seqs, conformer_dirs, locations=locations)
        print(f"[{label}] Precomputed-conformer mode: {len(conformer_dirs)} bioemu outputs for {len(unique_seqs)} "
              f"unique sequences (K={k_conformers})", flush=True)
        return D.build_shp_map(unique_seqs, num_samples=k_conformers, work_root=shp_work, conformer_map=conformer_map)
    a3m_paths = sorted(a3m_dir.glob("**/*.a3m")) if a3m_dir and a3m_dir.exists() else []
    if not a3m_paths:
        raise InputError(
            "Provide either precomputed BioEmu conformers (a zip of BioEmu job outputs, recommended for large "
            "datasets) or precomputed MSAs (one a3m file per unique sequence). Neither was supplied; the run has no "
            "network, so BioEmu cannot fetch an MSA itself."
        )
    msa_map = D.build_msa_map(unique_seqs, a3m_paths, locations=locations)
    print(f"[{label}] Inline BioEmu pre-pass for {len(unique_seqs)} unique sequences (K={k_conformers}, "
          f"a3m_files={len(a3m_paths)})", flush=True)
    return D.build_shp_map(unique_seqs, num_samples=k_conformers, work_root=shp_work, msa_map=msa_map)


# --------------------------------------------------------------------------------------------- the trainer, in this process

def _load_training_module():
    """The vendored upstream scripts/training.py, imported by path (its top-level imports need the vendored root on sys.path)."""
    import importlib.util

    root = D.DYNAMICSPLM_DIR
    if root not in sys.path:
        sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location("dplm_upstream_training", Path(root) / "scripts" / "training.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_trainer(yaml_path: Path) -> None:
    """upstream scripts/training.py main(): seed, environment, then run(config) (fit, reload the saved model, test)."""
    import yaml
    from easydict import EasyDict

    training = _load_training_module()
    with open(yaml_path, encoding="utf-8") as r:
        config = EasyDict(yaml.safe_load(r))
    if config.setting.seed:
        print("Found seed:", config.setting.seed)
        training.setup_seed(config.setting.seed)
    for k, v in config.setting.os_environ.items():
        if v is not None and k not in os.environ:
            os.environ[k] = str(v)
        elif k in os.environ:
            config.setting.os_environ[k] = os.environ[k]
    if config.setting.os_environ.NODE_RANK != 0:
        config.Trainer.logger = False
    # The trainer OPENS test_predictions.csv IN APPEND MODE (every model's loss_func), so a folder reused between two runs
    # (DPLM_WORKDIR, or a served predictor handling a second request there) would return the first run's rows too. Start
    # every run from an empty file; both the training and the serving path come through here.
    result_path = config.model.get("test_result_path")
    if result_path:
        Path(result_path).unlink(missing_ok=True)
    training.run(config)


# --------------------------------------------------------------------------------------------- finetune

def finetune(p: TrainParams, work: Path, out: Path, *, log_datasets=None, install_tracking=None) -> dict[str, Any]:
    """run_dynamicsplm.finetune(), minus the resume machinery. Returns what the caller needs to finish reporting."""
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    df = prepare_training_frame(p)
    input_csv = work / "input.csv"
    df.to_csv(input_csv, index=False)

    if p.task == "ppi":
        unique_seqs = list(dict.fromkeys(df["sequence_a"].tolist() + df["sequence_b"].tolist()))
        key = ["sequence_a", "sequence_b"]
    else:
        unique_seqs = list(dict.fromkeys(df["sequence"].tolist()))
        key = "sequence"
    locations = seq_row_map(df, ["sequence_a", "sequence_b"] if p.task == "ppi" else ["sequence"])

    conformer_dirs = extract_conformer_zip(p.conformer_zip, work / "conformers") if p.conformer_zip else None
    a3m_dir = stage_a3m(p.a3m_files, work / "msas") if p.a3m_files and not conformer_dirs else None
    shp_map = build_shp_map_for(unique_seqs, p.conformers, "dynamicsplm-finetune", work,
                                conformer_dirs=conformer_dirs, a3m_dir=a3m_dir, locations=locations)
    print(f"[dynamicsplm-finetune] SHP tensors generated for {len(shp_map)}/{len(unique_seqs)} sequences", flush=True)
    require_full_coverage(shp_map, unique_seqs, locations)
    for scratch in (work / "conformers", work / "msas"):
        shutil.rmtree(scratch, ignore_errors=True)  # the SHP maps replace them

    if p.task == "ppi":
        num_labels, task_subtype = 2, "classification"
        _, classes = D.detect_label_schema(df["label"])
        classes = classes or ["0", "1"]

        def write_lmdb(d, path):
            D.write_ppi_lmdb(d, path, shp_map=shp_map, label_classes=classes)
    else:
        task_subtype, classes = D.detect_label_schema(df["label"])
        num_labels = len(classes) if classes else None

        def write_lmdb(d, path):
            D.write_property_lmdb(d, path, task_subtype=task_subtype, shp_map=shp_map, label_classes=classes)

    train_df, valid_df, test_df = split_training_frame(p, df, task_subtype)
    held_out = test_df is not df  # stratified_split returns the same object when the split is off

    train_lmdb, valid_lmdb, test_lmdb = work / "train.lmdb", work / "valid.lmdb", work / "test.lmdb"
    write_lmdb(train_df, str(train_lmdb))
    if held_out:
        write_lmdb(valid_df, str(valid_lmdb))
        write_lmdb(test_df, str(test_lmdb))
        print(f"[dynamicsplm-finetune] {p.task} split: train={len(train_df)} valid={len(valid_df)} test={len(test_df)} "
              f"(validationSplit={p.validation_split}, classes={classes})", flush=True)
    else:
        shutil.copytree(train_lmdb, valid_lmdb, dirs_exist_ok=True)  # legacy default: train == valid == test
        shutil.copytree(train_lmdb, test_lmdb, dirs_exist_ok=True)
        print(f"[dynamicsplm-finetune] {p.task}: {len(df)} rows, no holdout split (validationSplit=0, classes={classes})",
              flush=True)
    if log_datasets is not None:
        log_datasets(train_df, valid_df, test_df, key, held_out)

    os.environ.pop("TAMARIND_SAMPLER_WEIGHTS_FILE", None)
    if p.class_weighting == "balanced":
        weights = D.compute_class_weights(train_df, classes, task_subtype)
        if weights:
            sample_weights = D.compute_sample_weights(train_df, classes, weights)
            weights_file = work / "sampler_weights.json"
            weights_file.write_text(json.dumps(sample_weights))
            os.environ["TAMARIND_SAMPLER_WEIGHTS_FILE"] = str(weights_file)
            print(f"[dynamicsplm-finetune] Class weighting balanced via WeightedRandomSampler: class weights="
                  f"{dict(zip(classes, weights))}, {len(sample_weights)} train samples", flush=True)
        else:
            print("[dynamicsplm-finetune] Class weighting requested but not applicable (regression, or a class has "
                  "zero support) - training unweighted", flush=True)

    yaml_path = work / "training_config.yaml"
    D.emit_training_yaml(task=p.task, out_path=yaml_path, train_lmdb=train_lmdb, valid_lmdb=valid_lmdb,
                         test_lmdb=test_lmdb, epochs=p.epochs, learning_rate=p.learning_rate, out_dir=out,
                         num_labels=num_labels)
    model_json = {"task": p.task}
    if classes is not None:
        model_json["label_classes"] = classes
    model_json["conformers"] = p.conformers
    if install_tracking is not None:
        install_tracking({"task_subtype": task_subtype, "classes": classes, "model_json": model_json,
                          "n_train": len(train_df), "held_out": held_out, "save_path": out / "model.pth"})
    print(f"[dynamicsplm-finetune] Invoking upstream training: task={p.task}, epochs={p.epochs}, lr={p.learning_rate}",
          flush=True)
    run_trainer(yaml_path)

    D.write_metadata(out, task=p.task, label_classes=classes, conformers=p.conformers)
    return {"task_subtype": task_subtype, "classes": classes, "held_out": held_out, "model_json": model_json,
            "predictions": out / "test_predictions.csv"}


# --------------------------------------------------------------------------------------------- inference

def canon_label(v) -> str:
    """run_dynamicsplm._canon_label"""
    s = str(v).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return s


def inference_k(metadata: dict, override: str | None) -> int:
    """run_dynamicsplm._inference_k: the training K unless the user set one."""
    trained_k = int(metadata.get("conformers") or 10)
    k = int(float(override)) if override else trained_k
    if k < 1:
        raise ValueError(f"Conformers per Protein must be at least 1, got {override}")
    if k != trained_k:
        print(f"[dynamicsplm-inference] Using K={k} conformers per protein (model was trained with K={trained_k})", flush=True)
    return k


def read_prediction_rows(tsv: Path, task: str, classes: list[str] | None) -> list[dict[str, Any]]:
    """The built-in's headerless test_predictions.csv, with the columns it implicitly had named.

    ppi            name_1 name_2 prob_0 prob_1 label
    classification name prob_0 .. prob_{k-1} label
    regression     name protein_type prediction label
    Every row also carries `score`: the positive-class probability (ppi), the probability of the predicted class
    (classification) or the predicted value (regression), and `predicted_class` for the classifiers.
    """
    import pandas as pd

    df = pd.read_csv(tsv, sep="\t", header=None)
    rows: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        v = r.tolist()
        if task == "ppi":
            probs = [float(x) for x in v[2:-1]]
            row = {"name_1": v[0], "name_2": v[1], **{f"prob_{i}": p for i, p in enumerate(probs)}, "label": v[-1]}
            row["score"] = probs[1] if len(probs) > 1 else probs[0]
        elif len(v) == 4 and classes is None:
            row = {"name": v[0], "protein_type": v[1], "prediction": float(v[2]), "label": v[3], "score": float(v[2])}
        else:
            probs = [float(x) for x in v[1:-1]]
            row = {"name": v[0], **{f"prob_{i}": p for i, p in enumerate(probs)}, "label": v[-1], "score": max(probs)}
        if classes and task != "regression":
            probs = [row[f"prob_{i}"] for i in range(len(classes)) if f"prob_{i}" in row]
            if probs:
                row["predicted_class"] = classes[max(range(len(probs)), key=probs.__getitem__)]
        rows.append(row)
    return rows


def numeric_labels(column) -> list[float] | None:
    """The values of a regression label column as floats, or None unless every row holds a finite number."""
    import numpy as np
    import pandas as pd

    values = pd.to_numeric(column, errors="coerce").to_numpy(dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        return None
    return values.tolist()


def predict_frame(df, metadata: dict, model_pth: Path, work: Path, *, k_conformers: int,
                  conformer_dirs: list[Path] | None, a3m_dir: Path | None, label_column: str = "",
                  label_header: str = "") -> tuple[list[dict], dict]:
    """run_dynamicsplm.inference(): conformers for the QUERY sequences, an LMDB, then the upstream trainer at 0 epochs.

    `df` already has sequence_a/sequence_b (ppi) or sequence (property) columns. `label_column` names the column of `df`
    that holds the true labels ("label" after `prepare_query_frame`); `label_header` is the user's own header for it, used
    only in messages. Returns (prediction rows, info)."""
    label_header = label_header or label_column
    work.mkdir(parents=True, exist_ok=True)
    out = work / "out"
    out.mkdir(exist_ok=True)
    task = metadata["task"]
    classes = metadata.get("label_classes")

    has_true_labels = False
    if label_column != "label" and "label" in df.columns:
        # `label` is the name the LMDB writer reads as the ground truth. A column of that name the caller did NOT pick as the
        # labelColumn is just another input column: left in place it was encoded as the truth (a crash when its values are
        # not classes or numbers), and renaming the chosen label column onto it would have made two `label` columns.
        df = df.drop(columns=["label"])
    if label_column and label_column in df.columns and classes:
        canon_to_class = {canon_label(c): c for c in classes}
        provided = df[label_column].map(canon_label)
        if set(provided).issubset(canon_to_class):
            df = df.rename(columns={label_column: "label"})
            df["label"] = provided.map(canon_to_class)
            has_true_labels = True
        else:
            print(f"[dynamicsplm-inference] labelColumn '{label_header}' outside the model's classes {classes}; "
                  "reporting predictions only.", flush=True)
            if label_column == "label" and "label" in df.columns:
                df = df.drop(columns=["label"])

    regression_labels = None
    if label_column and label_column in df.columns and not classes:
        regression_labels = numeric_labels(df[label_column])
        if regression_labels is None:
            print(f"[dynamicsplm-inference] labelColumn '{label_header}' is not numeric in every row; "
                  "reporting predictions only.", flush=True)
            if label_column == "label" and "label" in df.columns:
                df = df.drop(columns=["label"])

    if task == "ppi":
        unique_seqs = list(dict.fromkeys(df["sequence_a"].tolist() + df["sequence_b"].tolist()))
    else:
        unique_seqs = list(dict.fromkeys(df["sequence"].tolist()))
    locations = seq_row_map(df, ["sequence_a", "sequence_b"] if task == "ppi" else ["sequence"])
    shp_map = build_shp_map_for(unique_seqs, k_conformers, "dynamicsplm-inference", work,
                                conformer_dirs=conformer_dirs, a3m_dir=a3m_dir, locations=locations)
    require_full_coverage(shp_map, unique_seqs, locations)

    lmdb_path = work / "inference.lmdb"
    if "label" not in df.columns:
        df = df.assign(label=0)  # placeholder; inference ignores labels
    if task == "ppi":
        D.write_ppi_lmdb(df, str(lmdb_path), shp_map=shp_map, label_classes=classes)
    else:
        D.write_property_lmdb(df, str(lmdb_path), task_subtype="classification" if classes else "regression",
                              shp_map=shp_map, label_classes=classes)

    yaml_path = work / "inference_config.yaml"
    D.emit_training_yaml(task=task, out_path=yaml_path, train_lmdb=lmdb_path, valid_lmdb=lmdb_path, epochs=0,
                         learning_rate=2.0e-5, out_dir=out, num_labels=len(classes or []) or None)
    # The trainer loads from save_path: point it at the registered weights (read-only; a 0-epoch run never saves).
    import yaml
    config = yaml.safe_load(yaml_path.read_text())
    config["model"]["save_path"] = str(model_pth)
    yaml_path.write_text(yaml.safe_dump(config))
    run_trainer(yaml_path)

    tsv = out / "test_predictions.csv"
    rows = read_prediction_rows(tsv, task, classes)
    if regression_labels is not None:
        # The trainer's `label` column is the placeholder 0 for a regression model (the built-in reported "not supported for
        # this model"); the supplied numbers are carried into it, exactly as given, row by row.
        if len(rows) != len(regression_labels):
            raise RuntimeError(f"the trainer wrote {len(rows)} prediction rows for {len(regression_labels)} input rows")
        for row, value in zip(rows, regression_labels):
            row["label"] = value
        has_true_labels = True
    return rows, {"has_true_labels": has_true_labels, "predictions_tsv": tsv}
