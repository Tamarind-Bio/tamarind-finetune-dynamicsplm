"""CPU smoke through the REAL code path: `python train.py` (decorators, the vendored DynamicsPLM trainer on Lightning 1.8.4,
the real foldseek binary) on a synthetic 12-pair PPI table with synthetic BioEmu-style conformers, then the predictor on the
registered checkpoint, then the conformance checker.

What is real: the trainer, the SaProt base (35M here, the 650M in the image: same code, same vocabulary), foldseek 3Di
tokenization of the conformers, the LMDB writers, the checkpoint rule, the predictor. What is stood in: BioEmu itself (its
output, batch_*.npz with CA coordinates, is generated), and the GPU (fp32 on CPU through DPLM_ACCELERATOR/DPLM_PRECISION).

Needs (skips otherwise):  DPLM_BASE_DIR   a SaProt base directory (config.json, pytorch_model.bin, vocab.txt, tokenizer files)
                          FOLDSEEK_BIN    the foldseek executable for this machine
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import make_ppi_fixture, make_property_fixture

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(os.environ.get("DPLM_BASE_DIR", "/opt/dynamicsplm/SaProt_650M_AF2"))
FOLDSEEK = Path(os.environ.get("FOLDSEEK_BIN", "/opt/foldseek/bin/foldseek"))

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
pytestmark = pytest.mark.skipif(
    not (BASE / "config.json").is_file() or not FOLDSEEK.is_file(),
    reason="needs DPLM_BASE_DIR (a SaProt base directory) and FOLDSEEK_BIN (the foldseek executable)",
)

# macOS: Lightning on CPU is not affected, but keep MPS out of the picture anyway.
RUN_TRAIN = [sys.executable, "-c",
             "import torch; torch.backends.mps.is_available = lambda: False; import runpy; "
             "runpy.run_path('train.py', run_name='__main__')"]


def _env(tmp_path, **extra):
    env = {**os.environ, "TAMARIND_RUN_DIR": str(tmp_path / "run"), "TAMARIND_HYPERPARAMETERS": "",
           "DPLM_BASE_DIR": str(BASE), "FOLDSEEK_BIN": str(FOLDSEEK), "DPLM_ACCELERATOR": "cpu", "DPLM_PRECISION": "32",
           "DPLM_NUM_WORKERS": "0", "MASTER_PORT": "48731", "epochs": "4", "learningRate": "2e-5", "conformers": "3",
           "validationSplit": "0.25", "testSplit": "0.25", "classWeighting": "off"}
    env.update(extra)
    return env


def _chosen(run_dir: Path) -> Path:
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    best = max(records, key=lambda r: r["metrics"]["val/score"])
    path = Path(best["path"])
    return path if path.is_absolute() else run_dir / path


def _conformance(run_dir, *extra):
    return subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/score:max",
         "--require-file", "model.pth", "--require-file", "model.json", "--require-file", "tamarind_sidecar.json",
         "--source", "train.py", "predictor.py", *extra],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )


def test_ppi_train_then_predict(tmp_path):
    csv_path, zip_path = make_ppi_fixture(tmp_path)
    env = _env(tmp_path, taskType="ppi", csvFile=str(csv_path), labelColumn="interacts", proteinAColumn="protein_a",
               proteinBColumn="protein_b", conformerZip=str(zip_path))
    trained = subprocess.run(RUN_TRAIN, capture_output=True, text=True, cwd=ROOT, env=env, check=False)
    (tmp_path / "train.log").write_text(trained.stdout + trained.stderr)
    assert trained.returncode == 0, (trained.stdout + trained.stderr)[-4000:]

    run_dir = tmp_path / "run"
    check = _conformance(run_dir)
    assert check.returncode == 0, check.stdout + check.stderr
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {k for m in metrics for k in m}
    assert {"train/loss", "val/score", "val/acc", "val/auroc", "val/loss", "test/acc", "final/test/acc"} <= names
    datasets = [json.loads(line)["role"] for line in (run_dir / "datasets.jsonl").read_text().splitlines()]
    assert sorted(datasets) == ["test", "train", "validation"]

    model_dir = _chosen(run_dir)
    assert json.loads((model_dir / "model.json").read_text()) == {"task": "ppi", "label_classes": ["0", "1"], "conformers": 3}

    outs = []
    for attempt in range(2):
        out = tmp_path / f"pred{attempt}.csv"
        served = subprocess.run(
            [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:DynamicsPLMPredictor",
             "--weights", str(model_dir), "--input", f"csvFile={csv_path}", "--input", "proteinAColumn=protein_a",
             "--input", "proteinBColumn=protein_b", "--input", f"conformerZip={zip_path}", "--out", str(out)],
            capture_output=True, text=True, cwd=ROOT, check=False, env={**env, "TAMARIND_RUN_DIR": str(tmp_path / f"serve{attempt}")},
        )
        assert served.returncode == 0, (served.stdout + served.stderr)[-4000:]
        outs.append(out.read_text())
    assert outs[0] == outs[1], "two predictions of the same input differ"
    rows = list(csv.DictReader(outs[0].splitlines()))
    assert len(rows) == 12 and {"name_1", "name_2", "prob_0", "prob_1", "label", "score", "predicted_class"} <= set(rows[0])
    check = subprocess.run([sys.executable, "dev/check_conformance.py", str(run_dir), "--predictions", str(tmp_path / "pred0.csv"),
                            "--columns", "score"], capture_output=True, text=True, cwd=ROOT, check=False)
    assert "PASS  pred0.csv" in check.stdout


def test_regression_registers_metrics(tmp_path):
    csv_path, zip_path = make_property_fixture(tmp_path, rows=14, regression=True)
    env = _env(tmp_path, taskType="property", csvFile=str(csv_path), labelColumn="value", sequenceColumn="sequence",
               conformerZip=str(zip_path), epochs="3")
    trained = subprocess.run(RUN_TRAIN, capture_output=True, text=True, cwd=ROOT, env=env, check=False)
    assert trained.returncode == 0, (trained.stdout + trained.stderr)[-4000:]
    run_dir = tmp_path / "run"
    assert _conformance(run_dir).returncode == 0
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {k for m in metrics for k in m}
    assert {"val/loss", "val/score", "test/mse", "test/mae", "final/test/mse"} <= names  # the built-in registered none
    assert json.loads((_chosen(run_dir) / "model.json").read_text())["task"] == "property"
