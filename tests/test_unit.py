"""Pure-Python checks (no torch, no weights): input checks, splits, label schema, metrics, conformer matching,
the zip guard, the reporting shim, and config.json vs the decorators."""

import ast
import dataclasses
import itertools
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import make_ppi_fixture, make_sequences, write_conformer_npz

import dplm_data as D
import dplm_run
from dplm_tracking import Tracker, final_metrics

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("TAMARIND_METRICS_FILE", raising=False)
    monkeypatch.delenv("TAMARIND_OBJECTIVE", raising=False)
    from tamarind.finetune import runtime

    runtime._managed.clear()
    runtime._next_index = 0
    return tmp_path / "run"


def read_metrics(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- label schema and splits (ported unchanged)
def test_label_schema():
    assert D.detect_label_schema(pd.Series([0.1, 0.5, 2.0]))[0] == "regression"
    assert D.detect_label_schema(pd.Series(["a", "b", "a"])) == ("classification", ["a", "b"])
    assert D.detect_label_schema(pd.Series(list(range(30))))[0] == "regression"  # >20 distinct integers


def test_split_off_returns_the_same_frame():
    df = pd.DataFrame({"label": [0, 1] * 5, "sequence": ["A"] * 10})
    train, valid, test = D.stratified_split(df, 0.0, "classification")
    assert train is df and valid is df and test is df


def test_split_is_stratified_and_deterministic():
    df = pd.DataFrame({"label": [0] * 20 + [1] * 20, "sequence": list("A" * 40)})
    a = D.stratified_split(df, 0.25, "classification", test_frac=0.25)
    b = D.stratified_split(df, 0.25, "classification", test_frac=0.25)
    assert [len(x) for x in a] == [20, 10, 10] and all(x.equals(y) for x, y in zip(a, b))
    for part in a:
        assert set(part["label"]) == {0, 1}


def test_split_column_partitions_and_is_validated():
    df = pd.DataFrame({"label": [0, 1, 0, 1, 0, 1], "s": ["train", "train", "val", "val", "test", "test"]})
    train, valid, test = D.column_split(df, "s")
    assert (len(train), len(valid), len(test)) == (2, 2, 2) and "s" not in train.columns
    assert dplm_run.check_split_column(df, "s") == {"train": 2, "val": 2, "test": 2}
    with pytest.raises(dplm_run.InputError):
        dplm_run.check_split_column(df.assign(s="train"), "s")


def test_class_weights_and_sampler_weights():
    df = pd.DataFrame({"label": ["0"] * 9 + ["1"]})
    weights = D.compute_class_weights(df, ["0", "1"], "classification")
    assert weights == [pytest.approx(0.555556, abs=1e-6), 5.0]
    assert D.compute_sample_weights(df, ["0", "1"], weights)[-1] == 5.0
    assert D.compute_class_weights(df, ["0", "1"], "regression") is None


# ---------------------------------------------------------------- the metrics the model card gets
def test_classification_metrics_from_headerless_tsv(tmp_path):
    tsv = tmp_path / "test_predictions.csv"
    tsv.write_text("a\tb\t0.9\t0.1\t0\na\tb\t0.2\t0.8\t1\na\tb\t0.6\t0.4\t1\na\tb\t0.3\t0.7\t0\n")
    metrics = final_metrics("classification", tsv, D.classification_metrics_from_predictions)
    assert metrics["test/acc"] == 0.5 and metrics["test/auroc"] == 0.75 and "test/f1" in metrics  # 3 of 4 pos/neg pairs ordered


def test_regression_registers_metrics_the_built_in_never_did(tmp_path):
    tsv = tmp_path / "test_predictions.csv"
    rows = [(f"r{i}", "unknown", 0.1 * i + 0.01 * (i % 2), 0.1 * i) for i in range(8)]
    tsv.write_text("\n".join("\t".join(str(c) for c in r) for r in rows) + "\n")
    metrics = final_metrics("regression", tsv, D.classification_metrics_from_predictions)
    assert set(metrics) == {"test/mse", "test/mae", "test/spearman", "test/pearson", "test/r2"}
    assert metrics["test/spearman"] > 0.9


def test_prediction_rows_name_the_headerless_columns(tmp_path):
    ppi = tmp_path / "ppi.tsv"
    ppi.write_text("row_0_a\trow_0_b\t0.3000\t0.7000\t0\n")
    (row,) = dplm_run.read_prediction_rows(ppi, "ppi", ["0", "1"])
    assert row["name_1"] == "row_0_a" and row["score"] == 0.7 and row["predicted_class"] == "1" and row["label"] == 0
    reg = tmp_path / "reg.tsv"
    reg.write_text("row_0\tunknown\t1.5\t0\n")
    (row,) = dplm_run.read_prediction_rows(reg, "property", None)
    assert row["prediction"] == 1.5 and row["score"] == 1.5 and row["protein_type"] == "unknown"
    cls = tmp_path / "cls.tsv"
    cls.write_text("row_0\t0.1000\t0.2000\t0.7000\t2\n")
    (row,) = dplm_run.read_prediction_rows(cls, "property", ["a", "b", "c"])
    assert row["prob_2"] == 0.7 and row["score"] == 0.7 and row["predicted_class"] == "c"


# ---------------------------------------------------------------- conformer and a3m matching
def _predict_regression_frame(tmp_path, monkeypatch, df, label_column, classes=None, real_lmdb=False):
    """dplm_run.predict_frame for a property model with the conformer and trainer steps stubbed: the trainer's
    test_predictions.csv carries the placeholder label 0, as the real one does when no label was written to the LMDB.
    `classes` makes it a classifier; `real_lmdb` runs the real LMDB writer (which encodes the label column)."""
    import dplm_run

    seen = {}
    real_writer = dplm_run.D.write_property_lmdb
    monkeypatch.setattr(dplm_run, "build_shp_map_for", lambda *a, **k: {})
    monkeypatch.setattr(dplm_run, "require_full_coverage", lambda *a, **k: None)

    def write_lmdb(frame, path, **kwargs):
        seen["df"] = frame.copy()
        if real_lmdb:
            real_writer(frame, path, **kwargs)

    def emit_yaml(*, out_path, out_dir, **kwargs):
        out_path.write_text("model:\n  save_path: x\n")
        seen["out_dir"] = out_dir
        return out_path

    def run_trainer(yaml_path):
        if classes:
            lines = [f"row_{i}\t0.25\t0.75\t0" for i in range(len(seen["df"]))]
        else:
            lines = [f"row_{i}\tunknown\t{0.5 + i}\t0.0" for i in range(len(seen["df"]))]
        (seen["out_dir"] / "test_predictions.csv").write_text("\n".join(lines) + "\n")

    monkeypatch.setattr(dplm_run.D, "write_property_lmdb", write_lmdb)
    monkeypatch.setattr(dplm_run.D, "emit_training_yaml", emit_yaml)
    monkeypatch.setattr(dplm_run, "run_trainer", run_trainer)
    metadata = {"task": "property", **({"label_classes": classes} if classes else {})}
    rows, info = dplm_run.predict_frame(df, metadata, tmp_path / "model.pth", tmp_path / "work",
                                        k_conformers=1, conformer_dirs=None, a3m_dir=None, label_column=label_column)
    return rows, info, seen["df"]


@pytest.mark.parametrize("label_column,values,expected", [
    ("y", [0.1, -2.5, 1e-7], [0.1, -2.5, 1e-7]),   # supplied numbers come back exactly, not float32-rounded
    ("y", ["0.1", "2", " 3.5 "], [0.1, 2.0, 3.5]),  # numeric text is numeric
    ("label", [0.1, -2.5, 1e-7], [0.1, -2.5, 1e-7]),  # the column IS called label and was chosen: it stays the truth
    ("y", [0.1, None, 3.0], None),                  # a blank: prediction only, label stays the placeholder
    ("y", [0.1, "abc", 3.0], None),
    ("label", [0.1, "abc", 3.0], None),             # a column literally named label that is unusable must not reach the LMDB
])
def test_a_regression_model_carries_numeric_labels_into_the_label_column(tmp_path, monkeypatch, label_column, values, expected):
    df = pd.DataFrame({"sequence": ["AAAA", "CCCC", "DDDD"], label_column: values})
    rows, info, lmdb_df = _predict_regression_frame(tmp_path, monkeypatch, df, label_column)
    assert [r["prediction"] for r in rows] == [0.5, 1.5, 2.5]
    if expected is None:
        assert [r["label"] for r in rows] == [0.0, 0.0, 0.0] and not info["has_true_labels"]
        assert list(lmdb_df["label"]) == [0, 0, 0] and (label_column != "label" or "label" in lmdb_df)
    else:
        assert [r["label"] for r in rows] == expected and info["has_true_labels"]


def test_a_work_folder_reused_between_two_requests_returns_only_the_last_requests_rows(tmp_path, monkeypatch):
    # the real trainer opens test_predictions.csv in append mode; the fake one here does the same, through the real run_trainer
    import types

    import dplm_run

    calls = {"n": 0}

    def fake_run(config):
        calls["n"] += 1
        with open(config.model.test_result_path, "a") as w:
            for i in range(3):
                w.write(f"row_{i}\tunknown\t{calls['n'] * 10 + i}.0\t0.0\n")

    monkeypatch.setattr(dplm_run, "_load_training_module", lambda: types.SimpleNamespace(setup_seed=lambda seed: None, run=fake_run))
    monkeypatch.setattr(dplm_run, "build_shp_map_for", lambda *a, **k: {})
    monkeypatch.setattr(dplm_run, "require_full_coverage", lambda *a, **k: None)
    monkeypatch.setattr(dplm_run.D, "write_property_lmdb", lambda *a, **k: None)

    def emit_yaml(*, out_path, out_dir, **kwargs):
        out_path.write_text(f"setting:\n  seed: 0\n  os_environ:\n    NODE_RANK: 0\nTrainer: {{}}\nmodel:\n  save_path: x\n"
                            f"  test_result_path: {out_dir / 'test_predictions.csv'}\n")
        return out_path

    monkeypatch.setattr(dplm_run.D, "emit_training_yaml", emit_yaml)
    df = pd.DataFrame({"sequence": ["AAAA", "CCCC", "DDDD"]})
    work = tmp_path / "work"  # the same folder both times, as with DPLM_WORKDIR set
    for call in (1, 2):
        rows, _ = dplm_run.predict_frame(df, {"task": "property"}, tmp_path / "model.pth", work, k_conformers=1,
                                         conformer_dirs=None, a3m_dir=None)
        assert [r["prediction"] for r in rows] == [call * 10.0, call * 10.0 + 1, call * 10.0 + 2]


@pytest.mark.parametrize("classes,label_column,other", [
    # an unrelated column called `label` is not the ground truth; with the real writer it used to crash or be encoded as one
    (None, "", ["abc", "def", "ghi"]),            # regression, no labelColumn: text would fail float()
    (None, "y", ["abc", "def", "ghi"]),           # regression, another column chosen: that one is the truth
    (["0", "1"], "", ["cat", "dog", "cat"]),      # classifier, no labelColumn: not in the classes
    (["0", "1"], "y", ["cat", "dog", "cat"]),     # classifier, another column chosen: it is renamed to `label`, once
    (["0", "1"], "", [1, 0, 1]),                  # even when its values happen to be valid classes
])
def test_a_query_column_called_label_that_was_not_chosen_is_not_the_ground_truth(
        tmp_path, monkeypatch, classes, label_column, other):
    pytest.importorskip("lmdb")
    y = [1.5, -2.0, 0.25] if classes is None else ["1", "0", "1"]
    df = pd.DataFrame({"sequence": ["AAAA", "CCCC", "DDDD"], "label": other, "y": y})
    rows, _, lmdb_df = _predict_regression_frame(tmp_path, monkeypatch, df, label_column, classes=classes, real_lmdb=True)
    assert len(rows) == 3 and list(lmdb_df.columns).count("label") == 1  # never two columns of that name
    if not label_column:
        assert list(lmdb_df["label"]) == [0, 0, 0] and [float(r["label"]) for r in rows] == [0.0, 0.0, 0.0]
    elif classes is None:  # the chosen numbers are carried exactly (round 5); the writer only sees the placeholder
        assert list(lmdb_df["label"]) == [0, 0, 0] and [r["label"] for r in rows] == y
    else:  # the chosen classes are what the writer encodes
        assert list(lmdb_df["label"]) == y


def test_a_regression_model_without_a_label_column_reports_the_placeholder(tmp_path, monkeypatch):
    df = pd.DataFrame({"sequence": ["AAAA", "CCCC"], "y": [1.0, 2.0]})
    rows, info, _ = _predict_regression_frame(tmp_path, monkeypatch, df, "")
    assert [r["label"] for r in rows] == [0.0, 0.0] and not info["has_true_labels"]


def test_conformer_map_matches_by_the_npz_sequence_not_the_folder(tmp_path):
    seqs = make_sequences(3)
    dirs = []
    for i, s in enumerate(reversed(seqs)):  # folder order and names do not match the CSV order
        write_conformer_npz(tmp_path / f"zz{i}", s)
        dirs.append(tmp_path / f"zz{i}")
    mapping = D.build_conformer_map(seqs, dirs)
    for s in seqs:
        assert D.parse_npz_query(mapping[s]) == s
    with pytest.raises(ValueError, match="no matching precomputed BioEmu conformer output"):
        D.build_conformer_map(seqs + ["MKV" * 8], dirs)


def test_a3m_map_matches_by_query(tmp_path):
    seq = make_sequences(1)[0]
    a3m = tmp_path / "x.a3m"
    a3m.write_text(f">query\n{seq}\n>hit\n{seq}\n")
    assert D.build_msa_map([seq], [a3m])[seq] == a3m


def test_zip_with_a_path_outside_the_archive_is_refused(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape/batch_0.npz", b"x")
    with pytest.raises(dplm_run.InputError, match="outside the archive"):
        dplm_run.extract_conformer_zip(bad, tmp_path / "dest")
    assert not (tmp_path / "escape").exists()


def test_member_names_with_shell_metacharacters_are_extracted_under_safe_names(tmp_path):
    # the name of an uploaded shard ends up in the PDB path Foldseek is given: it must hold only [A-Za-z0-9._-]
    names = ["batch_$(touch pwned)_0.npz", "batch_;rm -rf x;_1.npz", "batch_`id`_2.npz", "batch_'q'\"_3.npz",
             "my job (1)/batch_4.npz", "batch_a b.npz", "batch_a;b.npz"]  # the last two become the same safe name
    seqs = make_sequences(len(names))
    zip_path = tmp_path / "hostile.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i, (name, seq) in enumerate(zip(names, seqs)):
            write_conformer_npz(tmp_path / f"src{i}", seq)
            zf.write(tmp_path / f"src{i}" / "batch_0.npz", arcname=name)
    dest = tmp_path / "dest"
    dirs = dplm_run.extract_conformer_zip(zip_path, dest)
    shards = [f for f in dest.rglob("*.npz") if "_by_sequence" not in f.parts]
    assert len(shards) == len(names)  # none lost to a name collision
    for f in shards:
        assert all(re.fullmatch(r"[A-Za-z0-9._-]+", part) for part in f.relative_to(dest).parts), f
        assert f.name.startswith("batch_") and f.suffix == ".npz"
    assert {D.parse_npz_query(d) for d in dirs} == set(seqs)  # and every shard is still readable by its sequence
    assert not (tmp_path / "pwned").exists() and not Path("pwned").exists()


def test_a_member_name_that_is_not_a_plain_relative_path_is_refused(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("a/../batch_0.npz", b"x")  # resolves inside the folder, so only the part check catches it
    with pytest.raises(dplm_run.InputError, match="plain relative path"):
        dplm_run.extract_conformer_zip(bad, tmp_path / "dest")
    with pytest.raises(dplm_run.InputError, match="plain relative path"):
        dplm_run.safe_member_parts("/abs/batch_0.npz")
    assert dplm_run.safe_member_parts("./job one/batch_0.npz") == ("job_one", "batch_0.npz")


def test_foldseek_is_called_with_an_argument_list_and_never_a_shell(tmp_path, monkeypatch):
    # the vendored get_struc_seq / transform_pdb_dir built a command string for the shell around the PDB path
    pytest.importorskip("Bio")
    import os
    import subprocess

    monkeypatch.syspath_prepend(str(ROOT / "dynamicsplm"))
    from utils import foldseek_util

    monkeypatch.chdir(tmp_path)
    fake_bin = tmp_path / "foldseek"
    fake_bin.write_text("")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        out = Path(cmd[-1])
        out.write_text(f"{Path(cmd[-2]).name}_A\tACD\tdvv\n")
        Path(str(out) + ".dbtype").write_text("")
        return subprocess.CompletedProcess(cmd, 0)

    def no_shell(*args, **kwargs):
        raise AssertionError("a command string reached a shell")

    monkeypatch.setattr(foldseek_util.subprocess, "run", fake_run)
    monkeypatch.setattr(os, "system", no_shell)
    monkeypatch.setattr(os, "popen", no_shell)
    for name in ["batch_$(touch_pwned)_0.pdb", "batch_;touch_pwned;_1.pdb", "batch_`touch_pwned`_2.pdb", "batch_'q'\"_3.pdb"]:
        pdb = tmp_path / name
        pdb.write_text("ATOM\n")
        result = foldseek_util.get_struc_seq(str(fake_bin), str(pdb), ["A"], plddt_mask=False)
        cmd, kwargs = calls[-1]
        assert isinstance(cmd, list) and cmd[0] == str(fake_bin) and str(pdb) in cmd  # one argument, untouched
        assert not kwargs.get("shell") and kwargs.get("check") is True
        assert result["A"][:2] == ("ACD", "dvv")
    folder = tmp_path / "pdbs;$(touch pwned)"
    folder.mkdir()
    foldseek_util.transform_pdb_dir(str(fake_bin), str(folder), "aa", str(tmp_path / "out.fasta"))
    cmd, kwargs = calls[-1]
    assert isinstance(cmd, list) and str(folder) in cmd and not kwargs.get("shell")
    assert not (tmp_path / "pwned").exists()


def test_the_bioemu_runner_script_holds_every_interpolated_string_as_a_literal(tmp_path, monkeypatch):
    hostile = '/x"); __import__("os").system("touch pwned"); ("'
    monkeypatch.setenv("BIOEMU_SO3_DIR", hostile)
    monkeypatch.setenv("BIOEMU_EMBEDS_DIR", hostile)
    monkeypatch.setattr(D.subprocess, "check_call", lambda *args, **kwargs: None)
    D._run_bioemu_subprocess("ACDE", 2, tmp_path / "out")
    tree = ast.parse((tmp_path / "out" / "_runner.py").read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "sample")
    literals = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    assert literals["cache_so3_dir"] == hostile and literals["cache_embeds_dir"] == hostile and literals["sequence"] == "ACDE"
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "system"]


def test_no_source_file_hands_a_command_string_to_a_shell():
    # the class, kept closed: no os.system / os.popen / shell=True anywhere in the repo's code (tests aside), and the only
    # exec() calls are the two vendored import statements built from the constant model and dataset paths dplm_data writes
    banned = re.compile(r"\bos\.(system|popen)\(|shell\s*=\s*True|\bgetoutput\(")
    hits, execs = [], set()
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if ".git" in rel.parts or "tests" in rel.parts or ".venv" in rel.parts:
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if banned.search(code):
                hits.append(f"{rel}:{number}")
            if code.strip().startswith("exec("):
                execs.add(str(rel))
    assert hits == []
    assert execs == {"dynamicsplm/dataset/data_interface.py", "dynamicsplm/model/model_interface.py"}


def test_zip_without_npz_is_refused(tmp_path):
    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w") as zf:
        zf.writestr("readme.txt", "no conformers here")
    with pytest.raises(dplm_run.InputError, match="batch_"):
        dplm_run.extract_conformer_zip(empty, tmp_path / "dest")


def test_flat_zip_is_grouped_by_each_npz_sequence(tmp_path):
    seqs = make_sequences(2)
    flat = tmp_path / "flat"
    flat.mkdir()
    for i, s in enumerate(seqs):
        write_conformer_npz(tmp_path / f"one{i}", s)
        (flat / f"batch_{i}.npz").write_bytes((tmp_path / f"one{i}" / "batch_0.npz").read_bytes())
    zip_path = tmp_path / "flat.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in sorted(flat.glob("*.npz")):
            zf.write(f, f.name)
    dirs = dplm_run.extract_conformer_zip(zip_path, tmp_path / "dest")
    assert len(dirs) == 2
    assert {D.parse_npz_query(d) for d in dirs} == set(seqs)


def test_a_folder_of_one_sequence_with_a_sub_folder_of_another_keeps_the_two_groups_apart(tmp_path):
    # Codex 4789083524: the readers glob batch_*.npz recursively, so a group returned as the parent folder also read the child's shards
    seq_a, seq_b = make_sequences(2)
    src = tmp_path / "src"
    write_conformer_npz(src / "job", seq_a)  # src/job/batch_0.npz carries sequence A
    write_conformer_npz(src / "job" / "nested", seq_b)  # src/job/nested/batch_0.npz carries sequence B
    zip_path = tmp_path / "nested.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in sorted(src.rglob("*.npz")):
            zf.write(f, f.relative_to(src).as_posix())
    dirs = dplm_run.extract_conformer_zip(zip_path, tmp_path / "dest")
    assert len(dirs) == 2 and {D.parse_npz_query(d) for d in dirs} == {seq_a, seq_b}
    for d in dirs:
        shards = sorted(Path(d).glob("**/batch_*.npz"))  # exactly what parse_npz_query and _shp_tensor_from_npz_dir read
        assert len(shards) == 1 and str(np.load(shards[0], allow_pickle=False)["sequence"]) == D.parse_npz_query(d)
    again = dplm_run.extract_conformer_zip(zip_path, tmp_path / "dest2")  # the grouping does not depend on the run
    assert [D.parse_npz_query(d) for d in again] == [D.parse_npz_query(d) for d in dirs]
    assert [d.name for d in again] == [d.name for d in dirs]


def test_an_archive_that_has_its_own_by_sequence_folders_is_accepted(tmp_path):
    # Codex 4789184814: with the group folders inside the extraction folder, a member called _by_sequence/00000/batch_0.npz WAS the
    # first group folder, so linking a file onto itself raised FileExistsError and then SameFileError and refused a valid upload
    seq_a, seq_b = make_sequences(2)
    src = tmp_path / "src"
    write_conformer_npz(src / "_by_sequence" / "00000", seq_a)
    write_conformer_npz(src / "_by_sequence" / "00001", seq_b)
    zip_path = tmp_path / "hostile_names.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in sorted(src.rglob("*.npz")):
            zf.write(f, f.relative_to(src).as_posix())
    dest = tmp_path / "dest"
    dirs = dplm_run.extract_conformer_zip(zip_path, dest)
    assert {D.parse_npz_query(d) for d in dirs} == {seq_a, seq_b} and len(dirs) == 2
    assert all(dest.resolve() not in d.resolve().parents and d != dest for d in dirs)  # the groups are outside the extracted tree
    assert (dest / "_by_sequence" / "00000" / "batch_0.npz").is_file()  # and the member landed where the archive put it


def _conformer_zip(tmp_path, name, sequence):
    src = tmp_path / f"src_{name}"
    write_conformer_npz(src / f"job_{name}", sequence)
    zip_path = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in sorted(src.rglob("*.npz")):
            zf.write(f, f.relative_to(src).as_posix())
    return zip_path


def test_a_staging_folder_reused_by_a_second_request_holds_only_that_requests_files(tmp_path):
    # DPLM_WORKDIR reuse: the conformers and MSAs are globbed recursively, so a leftover file would stand in for a sequence
    # the second request never supplied
    seq_a, seq_b = make_sequences(2)
    dest = tmp_path / "work" / "conformers"
    first = dplm_run.extract_conformer_zip(_conformer_zip(tmp_path, "a", seq_a), dest)
    assert {D.parse_npz_query(d) for d in first} == {seq_a}
    second = dplm_run.extract_conformer_zip(_conformer_zip(tmp_path, "b", seq_b), dest)
    assert {D.parse_npz_query(d) for d in second} == {seq_b} and not (dest / "job_a").exists()

    a3m = [tmp_path / f"q{i}.a3m" for i in range(3)]
    for f in a3m:
        f.write_text(">q\nAAAA\n")
    msas = tmp_path / "work" / "msas"
    dplm_run.stage_a3m(a3m, msas)
    assert len(list(msas.glob("**/*.a3m"))) == 3
    dplm_run.stage_a3m(a3m[:1], msas)
    assert [f.relative_to(msas).as_posix() for f in msas.glob("**/*.a3m")] == ["0/q0.a3m"]


@pytest.mark.parametrize("writer", ["ppi", "property"])
def test_an_lmdb_path_reused_by_a_second_write_keeps_none_of_the_first_rows(tmp_path, writer):
    lmdb = pytest.importorskip("lmdb")

    def write(n):
        path = str(tmp_path / "x.lmdb")
        if writer == "ppi":
            df = pd.DataFrame({"sequence_a": ["AAAA"] * n, "sequence_b": ["CCCC"] * n, "label": ["0", "1", "0", "1", "0"][:n]})
            D.write_ppi_lmdb(df, path)
        else:
            df = pd.DataFrame({"sequence": ["AAAA"] * n, "label": [0.5] * n})
            D.write_property_lmdb(df, path, task_subtype="regression")
        env = lmdb.open(path, readonly=True, lock=False)
        entries = env.stat()["entries"]
        env.close()
        return entries

    assert write(5) == 5 + 1  # the rows and the `length` key
    assert write(2) == 2 + 1  # a shorter second write must not keep rows 2 to 4


def test_no_conformers_and_no_a3m_is_an_error_not_a_network_call(tmp_path):
    with pytest.raises(dplm_run.InputError, match="Neither was supplied"):
        dplm_run.build_shp_map_for(["AAAA"], 3, "t", tmp_path, conformer_dirs=None, a3m_dir=None)


def _csv_with_extra_column(path, columns, extra, position, n=12):
    """The listed columns plus one more called `extra`, before or after them; every column holds data of its own."""
    names = list(columns)
    names.insert(0 if position == "before" else len(names), extra)
    values = {"pa": lambda i: "AAAA", "pb": lambda i: "CCCC", "sq": lambda i: "DDDD", "y": lambda i: i % 2, extra: lambda i: f"x{i}"}
    values["yr"] = lambda i: 0.5 + i
    path.write_text("\n".join([",".join(names)] + [",".join(str(values[c](i)) for c in names) for i in range(n)]) + "\n")
    return path


NEUTRAL = {"sequence_a": "pa", "sequence_b": "pb", "sequence": "sq", "label": "y", "split": "fold"}
FIELD_OF = {canonical: field for field, (canonical, _) in dplm_run.COLUMN_FIELDS.items()}
ROW_DATA = {  # what each chosen column holds, so a mix-up between any two of them is visible
    "sequence_a": lambda i: "AAAA", "sequence_b": lambda i: "CCCC", "sequence": lambda i: "DDDD",
    "split": lambda i: ["train", "train", "val", "test"][i % 4],
}


def _matrix_cases(task, roles):
    """EVERY way the headers the user chose for `roles` (each a form field that names a CSV column) can meet the names the
    port reads: each chosen column is called its own neutral name or any canonical name of the task (all injective choices,
    swaps included), and one more, unselected column may be called any canonical name no chosen column uses (or there is none)."""
    canonical = TASK_ROLES[task]
    cases = []
    for headers in itertools.product(*[[NEUTRAL[r], *canonical] for r in roles]):
        if len(set(headers)) < len(headers):
            continue
        for extra in [None, *[c for c in roles if c not in headers]]:  # only the names this rename reads are set aside
            cases.append(pytest.param(task, dict(zip(roles, headers)), extra, id=f"{task}-{'/'.join(headers)}-{extra}"))
    return cases


TASK_ROLES = {"ppi": ["sequence_a", "sequence_b", "label", "split"], "property": ["sequence", "label", "split"]}


def _matrix_csv(path, task, headers, extra, n=12):
    columns = {}
    for role, header in headers.items():
        if role == "label":
            columns[header] = (lambda i: i % 2) if task == "ppi" else (lambda i: 0.5 + i)
        else:
            columns[header] = ROW_DATA[role]
    if extra:
        columns[extra] = lambda i: f"x{i}"
    path.write_text("\n".join([",".join(columns)] + [",".join(str(f(i)) for f in columns.values()) for i in range(n)]) + "\n")
    return path


def _expected_frame(df, headers, extra, n=12):
    for role in headers:
        if role in ROW_DATA:
            assert [df[role].iloc[i] for i in range(n)] == [ROW_DATA[role](i) for i in range(n)], role
    assert len(set(df.columns)) == len(df.columns)  # never two columns of one name
    if extra:
        assert list(df[f"{extra}.1"]) == [f"x{i}" for i in range(n)]  # set aside, carried, never read as data


def test_every_form_field_that_names_a_csv_column_is_in_the_one_list():
    # the list the renames are fed from must be the form's columns, and the matrix below covers every entry of it
    config_inputs = json.loads((ROOT / "config.json").read_text())["inputs"]
    assert {i["name"] for i in config_inputs if i["name"].endswith("Column")} == set(dplm_run.COLUMN_FIELDS)
    predictor_inputs = _decorator_kwargs("predictor.py", "predictor")["inputs"]
    assert {i["name"] for i in predictor_inputs if i["name"].endswith("Column")} == set(dplm_run.PREDICT_COLUMN_FIELDS)
    params = {f.name for f in dataclasses.fields(dplm_run.TrainParams)}
    assert {attr for _, attr in dplm_run.COLUMN_FIELDS.values()} <= params
    assert {c for c, _ in dplm_run.COLUMN_FIELDS.values()} == set().union(*TASK_ROLES.values())
    assert {tuple(v) for v in dplm_run.TASK_COLUMNS.values()} == {tuple(v) for v in TASK_ROLES.values()}


@pytest.mark.parametrize("task,headers,extra",
                         _matrix_cases("ppi", TASK_ROLES["ppi"]) + _matrix_cases("property", TASK_ROLES["property"]))
def test_every_chosen_column_wins_and_every_unselected_collision_is_set_aside_in_training(tmp_path, task, headers, extra):
    csv = _matrix_csv(tmp_path / "t.csv", task, headers, extra)
    p = dplm_run.TrainParams(task=task, csv_path=csv, **{
        dplm_run.COLUMN_FIELDS[FIELD_OF[role]][1]: header for role, header in headers.items()})
    df = dplm_run.prepare_training_frame(p)
    _expected_frame(df, headers, extra)
    assert set(df["label"]) == ({"0", "1"} if task == "ppi" else {0.5 + i for i in range(12)})
    train, valid, test = dplm_run.split_training_frame(p, df, "classification" if task == "ppi" else "regression")
    assert (len(train), len(valid), len(test)) == (6, 3, 3) and "split" not in train.columns  # the split column was the user's


def _run_predictor(tmp_path, monkeypatch, task, csv, columns, classes=None):
    """predictor.predict with the conformer and trainer steps stubbed. Returns (rows, the frame the LMDB writer got)."""
    import predictor

    seen = {}
    monkeypatch.setattr(dplm_run, "build_shp_map_for", lambda *a, **k: {})
    monkeypatch.setattr(dplm_run, "require_full_coverage", lambda *a, **k: None)
    for name in ("write_ppi_lmdb", "write_property_lmdb"):
        monkeypatch.setattr(dplm_run.D, name, lambda frame, path, **kw: seen.update(df=frame.copy()))

    def emit_yaml(*, out_path, out_dir, **kwargs):
        out_path.write_text("model:\n  save_path: x\n")
        seen["out_dir"] = out_dir
        return out_path

    def run_trainer(yaml_path):
        n = len(seen["df"])
        if task == "ppi":
            lines = [f"row_{i}_a\trow_{i}_b\t0.25\t0.75\t0" for i in range(n)]
        elif classes:
            lines = [f"row_{i}\t0.25\t0.75\t0" for i in range(n)]
        else:
            lines = [f"row_{i}\tunknown\t{0.5 + i}\t0.0" for i in range(n)]
        (seen["out_dir"] / "test_predictions.csv").write_text("\n".join(lines) + "\n")

    monkeypatch.setattr(dplm_run.D, "emit_training_yaml", emit_yaml)
    monkeypatch.setattr(dplm_run, "run_trainer", run_trainer)
    model = predictor.DynamicsPLMPredictor()
    model.metadata = {"task": task, **({"label_classes": classes} if classes else {})}
    model.weights = tmp_path
    return model.predict({"csvFile": str(csv), **columns}), seen["df"]


@pytest.mark.parametrize("task,headers,extra",
                         _matrix_cases("ppi", ["sequence_a", "sequence_b", "label"])
                         + _matrix_cases("property", ["sequence", "label"]))
def test_every_chosen_column_wins_and_every_unselected_collision_is_set_aside_in_a_query(
        tmp_path, monkeypatch, task, headers, extra):
    # the predictor declares every column field but the split column (dplm_run.PREDICT_COLUMN_FIELDS). The true labels must
    # reach the output whatever the label column is called (a label column called `sequence` used to be set aside while the
    # protein column took its name, and the protein sequences were then read as the labels)
    assert {FIELD_OF[r] for r in headers} <= set(dplm_run.PREDICT_COLUMN_FIELDS)
    csv = _matrix_csv(tmp_path / "q.csv", task, headers, extra)
    columns = {FIELD_OF[role]: header for role, header in headers.items()}
    if task == "ppi":
        rows, df = _run_predictor(tmp_path, monkeypatch, task, csv, columns, classes=["0", "1"])
        assert [str(v) for v in df["label"]] == [str(i % 2) for i in range(12)]  # what the writer encodes as the truth
        assert {r["sequence_a"] for r in rows} == {"AAAA"} and {r["sequence_b"] for r in rows} == {"CCCC"}
    else:
        rows, df = _run_predictor(tmp_path, monkeypatch, task, csv, columns)
        assert [r["label"] for r in rows] == [0.5 + i for i in range(12)]  # regression labels are carried exactly
        assert list(df["label"]) == [0.5 + i for i in range(12)] and {r["sequence"] for r in rows} == {"DDDD"}
    _expected_frame(df, {r: h for r, h in headers.items() if r != "split"}, extra)


def _required_cases():
    """(task, form field, canonical name) for every column field a task needs, taken from the one list: the sequence fields
    that apply to the task, and `label` (needed to train, optional to predict)."""
    return [(task, field, canonical) for task, names in dplm_run.TASK_COLUMNS.items()
            for field, (canonical, _) in dplm_run.COLUMN_FIELDS.items() if canonical in names and canonical != "split"]


@pytest.mark.parametrize("task,field,canonical", _required_cases())
def test_a_column_field_the_task_needs_is_required_with_a_message_in_training_and_in_a_query(tmp_path, task, field, canonical):
    # these inputs are optional in config.json (which of them apply depends on the task), so a submission can omit one:
    # it used to be accepted with the label alone and fail later on a missing canonical column
    roles = [r for r in TASK_ROLES[task] if r != "split"]
    csv = _matrix_csv(tmp_path / "t.csv", task, {r: NEUTRAL[r] for r in roles}, None)
    headers = {FIELD_OF[r]: NEUTRAL[r] for r in roles if FIELD_OF[r] != field}
    params = {attr: headers.get(f, "") for f, (_, attr) in dplm_run.COLUMN_FIELDS.items()}
    with pytest.raises(dplm_run.InputError, match=field):
        dplm_run.prepare_training_frame(dplm_run.TrainParams(task=task, csv_path=csv, **params))
    if canonical == "label":  # a prediction does not need labels
        df, label_name = dplm_run.prepare_query_frame(csv, task, headers)
        assert label_name == "" and len(df) == 12
    else:
        with pytest.raises(dplm_run.InputError, match=field):
            dplm_run.prepare_query_frame(csv, task, headers)


def test_a_label_column_that_is_also_the_protein_column_gives_predictions_without_labels(tmp_path, monkeypatch):
    csv = tmp_path / "q.csv"
    csv.write_text("sq\n" + "\n".join("DDDD" for _ in range(3)) + "\n")
    rows, df = _run_predictor(tmp_path, monkeypatch, "property", csv, {"sequenceColumn": "sq", "labelColumn": "sq"})
    assert [r["label"] for r in rows] == [0.0, 0.0, 0.0] and set(df["sequence"]) == {"DDDD"}


def test_one_column_selected_for_two_roles_is_refused_with_a_message(tmp_path):
    csv = _csv_with_extra_column(tmp_path / "t.csv", ["pa", "pb", "y"], "other", "after")
    p = dplm_run.TrainParams(task="ppi", csv_path=csv, label_column="y", protein_a_column="pa", protein_b_column="pa")
    with pytest.raises(dplm_run.InputError, match="selected for both sequence_a and sequence_b"):
        dplm_run.prepare_training_frame(p)


def test_training_frame_checks(tmp_path):
    csv, _ = make_ppi_fixture(tmp_path)
    p = dplm_run.TrainParams(task="ppi", csv_path=csv, label_column="interacts", protein_a_column="protein_a",
                             protein_b_column="protein_b")
    df = dplm_run.prepare_training_frame(p)
    assert {"sequence_a", "sequence_b", "label"} <= set(df.columns) and set(df["label"]) == {"0", "1"}
    with pytest.raises(dplm_run.InputError, match="Test Split needs a Validation Split"):
        dplm_run.prepare_training_frame(dplm_run.TrainParams(**{**p.__dict__, "test_split": 0.1}))
    with pytest.raises(dplm_run.InputError, match="missing required column"):
        dplm_run.prepare_training_frame(dplm_run.TrainParams(**{**p.__dict__, "label_column": "nope"}))
    # a one-class label column is refused up front (PPI: one distinct value; property: one class, e.g. every label the same integer)
    one_class_ppi = tmp_path / "one_class_ppi.csv"
    one_class_ppi.write_text("a,b,y\n" + "\n".join("AAAA,CCCC,1" for _ in range(8)) + "\n")
    with pytest.raises(dplm_run.InputError, match="only one distinct value"):
        dplm_run.prepare_training_frame(dplm_run.TrainParams(
            task="ppi", csv_path=one_class_ppi, label_column="y", protein_a_column="a", protein_b_column="b"))
    one_class_prop = tmp_path / "one_class_prop.csv"
    one_class_prop.write_text("s,y\n" + "\n".join("AAAA,3" for _ in range(8)) + "\n")
    with pytest.raises(dplm_run.InputError, match="only one distinct value"):
        dplm_run.prepare_training_frame(dplm_run.TrainParams(
            task="property", csv_path=one_class_prop, label_column="y", sequence_column="s"))
    # an explicit split column that leaves a class out of train is refused (PPI and property classification); a split that covers
    # every class in train is accepted
    uneven = tmp_path / "uneven.csv"
    uneven.write_text("a,b,y,s\n" + "\n".join(
        ["AAAA,CCCC,0,train" for _ in range(4)] + ["AAAA,CCCC,0,val", "AAAA,CCCC,1,val", "AAAA,CCCC,0,test", "AAAA,CCCC,1,test"]) + "\n")
    with pytest.raises(dplm_run.InputError, match=r"hold no example of class\(es\) \['1'\]"):
        dplm_run.prepare_training_frame(dplm_run.TrainParams(
            task="ppi", csv_path=uneven, label_column="y", protein_a_column="a", protein_b_column="b", split_column="s"))
    uneven_prop = tmp_path / "uneven_prop.csv"
    uneven_prop.write_text("q,y,s\n" + "\n".join(
        ["AAAA,cat,train" for _ in range(4)] + ["AAAA,cat,val", "AAAA,dog,val", "AAAA,cat,test", "AAAA,dog,test"]) + "\n")
    with pytest.raises(dplm_run.InputError, match=r"hold no example of class\(es\) \['dog'\]"):
        dplm_run.prepare_training_frame(dplm_run.TrainParams(
            task="property", csv_path=uneven_prop, label_column="y", sequence_column="q", split_column="s"))
    covered = tmp_path / "covered.csv"
    covered.write_text("a,b,y,s\n" + "\n".join(
        ["AAAA,CCCC,0,train", "AAAA,CCCC,1,train", "AAAA,CCCC,0,val", "AAAA,CCCC,1,val", "AAAA,CCCC,0,test", "AAAA,CCCC,1,test"]) + "\n")
    assert len(dplm_run.prepare_training_frame(dplm_run.TrainParams(
        task="ppi", csv_path=covered, label_column="y", protein_a_column="a", protein_b_column="b", split_column="s"))) == 6
    # a constant NON-integer label is regression, not one class: still accepted
    constant_regression = tmp_path / "constant_regression.csv"
    constant_regression.write_text("s,y\n" + "\n".join("AAAA,0.5" for _ in range(8)) + "\n")
    assert len(dplm_run.prepare_training_frame(dplm_run.TrainParams(
        task="property", csv_path=constant_regression, label_column="y", sequence_column="s"))) == 8


# ---------------------------------------------------------------- the reporting shim, with a fake model
class FakeModel:
    def __init__(self):
        self.step = 0
        self.epoch = 0

        class Sched:
            @staticmethod
            def get_last_lr():
                return [2e-5]

        self.lr_scheduler = Sched()


def make_tracker(subtype="classification", total_steps=10):
    return Tracker(task_subtype=subtype, total_steps=total_steps, model_json={"task": "ppi", "conformers": 3},
                   sidecar={"tool": "dynamicsplm-finetune"}, save_path=Path("/nonexistent"))


def test_sixteen_micro_batches_report_one_mean_point(run_dir):
    tracker = make_tracker()
    model = FakeModel()
    for i in range(16):
        tracker.on_info(model, {"train_acc": float(i % 2), "train_auroc": 0.5, "train_loss": float(i), "avg_gate": 0})
    model.step = 1
    tracker.on_info(model, {"train_acc": 1.0, "train_auroc": 0.5, "train_loss": 4.0, "avg_gate": 0})
    tracker.flush()
    points = [m for m in read_metrics(run_dir) if "train/loss" in m]
    assert [(p["step"], p["train/loss"]) for p in points] == [(0, 7.5), (1, 4.0)]
    assert points[0]["train/acc"] == 0.5 and points[0]["train/lr"] == 2e-5
    assert not any("avg_gate" in k for m in points for k in m)
    # the per-micro-batch training AUROC (a single label each, so undefined) is never reported; the validation one is
    assert not any("auroc" in k for m in points for k in m)


def test_regression_train_loss_is_counted_once(run_dir):
    tracker = make_tracker("regression")
    model = FakeModel()
    tracker.on_info(model, {"train_loss": 2.0, "loss": 2.0, "task_loss": 2.0, "avg_gate": 0})
    tracker.flush()
    (point,) = [m for m in read_metrics(run_dir) if "train/loss" in m]
    assert point["train/loss"] == 2.0 and "train/task_loss" not in point


@pytest.mark.parametrize("subtype,info,score", [
    ("classification", {"valid_acc": 0.75, "valid_auroc": 0.9, "valid_loss": 0.4}, 0.75),
    ("regression", {"valid_loss": 0.25}, -0.25),
])
def test_val_score_is_the_built_in_selection_metric_higher_is_better(run_dir, subtype, info, score):
    tracker = make_tracker(subtype)
    model = FakeModel()
    model.step = 5
    tracker.on_info(model, info)
    (point,) = [m for m in read_metrics(run_dir) if "val/score" in m]
    assert point["val/score"] == score and point["step"] == 5 and point["val/loss"] == info["valid_loss"]


def test_checkpoint_is_the_complete_artifact(run_dir, tmp_path):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"weights")
    tracker = Tracker(task_subtype="classification", total_steps=10, model_json={"task": "ppi", "label_classes": ["0", "1"],
                      "conformers": 3}, sidecar={"tool": "dynamicsplm-finetune"}, save_path=weights)
    model = FakeModel()
    model.step = 4
    tracker.on_info(model, {"valid_acc": 0.5, "valid_auroc": 0.5, "valid_loss": 0.7})
    tracker.on_saved(model)
    (record,) = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()]
    folder = Path(record["path"]) if Path(record["path"]).is_absolute() else run_dir / record["path"]
    assert (folder / "model.pth").read_bytes() == b"weights"
    assert json.loads((folder / "model.json").read_text()) == {"task": "ppi", "label_classes": ["0", "1"], "conformers": 3}
    assert json.loads((folder / "tamarind_sidecar.json").read_text())["conformers"] == 3
    assert record["metrics"]["val/score"] == 0.5


# ---------------------------------------------------------------- config.json agrees with the decorators
def _decorator_kwargs(path, name):
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "attr", "") == name:
                    out = {}
                    for kw in dec.keywords:
                        try:
                            out[kw.arg] = ast.literal_eval(kw.value)
                        except ValueError:  # holds a tm.Int(...) call
                            out[kw.arg] = None
                    return out
    raise AssertionError(f"no @tm.{name} in {path}")


def test_resources_in_config_json_match_the_decorators_and_the_platform_limits():
    config = json.loads((ROOT / "config.json").read_text())
    train = _decorator_kwargs("train.py", "training_run")
    predictor = _decorator_kwargs("predictor.py", "predictor")
    assert (config["gpuType"], config["memory"], config["cpu"]) == (train["gpu"], train["memory"], train["cpu"])
    assert train["timeout_hours"] <= 24 and predictor["memory"] in {"8Gi", "12Gi", "24Gi", "32Gi", "48Gi", "64Gi", "90Gi"}
    assert predictor["outputs"] == {"score": "number"}


def test_predictor_inputs_avoid_the_names_the_platform_stamps_on_a_prediction_job():
    inputs = _decorator_kwargs("predictor.py", "predictor")["inputs"]
    assert not {i["name"] for i in inputs} & {"model", "modelId", "baseModel", "trainingJob", "task"}


def test_conformer_files_input_became_a_zip_and_a3m_stays_a_list():
    config = json.loads((ROOT / "config.json").read_text())
    names = {i["name"]: i for i in config["inputs"]}
    assert names["conformerZip"]["extension"] == ["zip"] and names["msaFiles"]["list"] is True
    assert "conformerFiles" not in names


def test_no_input_uses_a3mfiles_the_name_the_platform_reserves_for_its_msa_staging():
    """Staging 2026-12-03 (boltz-affinity): a custom tool's job that carries `a3mFiles` goes through the platform's MSA staging
    (tamarind-utils get_inputs.stage_custom_msas), which refuses it without a `sequence` setting. Neither this tool's training job nor its
    prediction job has one, so the MSA input is `msaFiles` in config.json, the training run and the predictor."""
    config_names = {i["name"] for i in json.loads((ROOT / "config.json").read_text())["inputs"]}
    predictor_names = {i["name"] for i in _decorator_kwargs("predictor.py", "predictor")["inputs"]}
    assert "a3mFiles" not in config_names | predictor_names
    assert "msaFiles" in config_names and "msaFiles" in predictor_names
    assert "a3mFiles" not in (ROOT / "run.sh").read_text() and "a3mFiles" not in (ROOT / "train.py").read_text()


def test_vocab_is_read_lazily_not_at_import(tmp_path, monkeypatch):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["<cls>", "<pad>", "<eos>", "<unk>", "<mask>"] + [a + b for a in "AC" for b in "pa#"]))
    monkeypatch.setattr(D, "SAPROT_WEIGHTS_PATH", str(tmp_path))
    assert D.struct_vocab() == ["p", "a"]
    assert np.array_equal(D.tokens_to_head_weights(["pa", "pp"]).shape, (2, 2))
