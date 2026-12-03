"""The vendored PPI and classification models build their metrics the way upstream does (`AUROC(task="binary")`, `Accuracy()`).
Run them for real under the torchmetrics the Dockerfile pins (0.9.3): they must construct, update and compute. The same file runs
the vendored checkpoint-selection rule (`check_save_condition`) for real. Skipped when torch and torchmetrics are not installed
(the CPU smoke job installs them)."""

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


@pytest.mark.parametrize(
    "mode,values,saved",
    [
        ("min", [0.5, 0.0, 0.3, 0.0, 0.1], [0.5, 0.0]),  # a zero loss is the best: later, worse values must not overwrite it
        ("max", [0.0, 0.0, 0.5, 0.2], [0.0, 0.5]),  # a zero accuracy is a value: an equal one is not an improvement
        ("max", [0.5, 0.4, 0.5, 0.6], [0.5, 0.6]),  # unchanged behaviour away from zero
    ],
)
def test_checkpoint_selection_treats_an_exact_zero_as_a_value(tmp_path, monkeypatch, mode, values, saved):
    import types

    model_class = _model_class()
    from torch import distributed as dist

    monkeypatch.setattr(dist, "get_rank", lambda: 0)  # the trainer runs this under DDP; a unit test has no process group
    seen = []
    stub = types.SimpleNamespace(save_path=str(tmp_path / "out" / "model.pth"))
    stub.save_checkpoint = lambda info=None: seen.append(stub.best_value)
    for value in values:
        model_class.check_save_condition(stub, value, mode)
    assert seen == saved
