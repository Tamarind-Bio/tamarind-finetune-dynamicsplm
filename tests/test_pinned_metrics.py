"""The vendored PPI and classification models build their metrics the way upstream does (`AUROC(task="binary")`, `Accuracy()`).
Run them for real under the torchmetrics the Dockerfile pins (0.9.3): they must construct, update and compute. Skipped when torch
and torchmetrics are not installed (the CPU smoke job installs them)."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
torchmetrics = pytest.importorskip("torchmetrics")

ROOT = Path(__file__).resolve().parent.parent


def _model_class():
    sys.path.insert(0, str(ROOT / "dynamicsplm"))
    pytest.importorskip("pytorch_lightning")
    pytest.importorskip("transformers")
    from model.dynamic_plm.dynamic_plm_ppi_model import DynamicPLMPPIModel

    return DynamicPLMPPIModel


def test_pinned_torchmetrics_is_the_one_the_dockerfile_names():
    pinned = [line for line in (ROOT / "Dockerfile").read_text().splitlines() if "torchmetrics==" in line]
    assert pinned and f"torchmetrics=={torchmetrics.__version__}" in pinned[0], (
        f"installed torchmetrics {torchmetrics.__version__} is not the Dockerfile's pin: {pinned}"
    )


def test_ppi_metrics_construct_and_compute_under_the_pin():
    model_class = _model_class()
    metrics = model_class.initialize_metrics(None, "valid")
    assert set(metrics) == {"valid_acc", "valid_auroc"}
    target = torch.tensor([0, 1, 1, 0])
    metrics["valid_auroc"].update(torch.tensor([0.1, 0.8, 0.4, 0.7]), target)  # 3 of 4 positive/negative pairs ordered
    metrics["valid_acc"].update(torch.tensor([[2.0, 1.0], [0.0, 3.0], [0.0, 1.0], [0.0, 2.0]]), target)
    assert float(metrics["valid_auroc"].compute()) == pytest.approx(0.75)
    assert float(metrics["valid_acc"].compute()) == pytest.approx(0.75)
