"""Reporting for the DynamicsPLM trainer: one shim on the funnel every metric already goes through.

DynamicsPLM's AbstractModel.log_info(info) receives every training dict (once per micro-batch: the batch size is 1 and
gradients accumulate over 16 of them), every validation dict (twice per epoch) and the test dict, and then does nothing
because the config has logger: False. `Tracker.install()` replaces it with a function that reports through tm_track and
wraps AbstractModel.save_checkpoint (called by check_save_condition when the checkpoint-selection metric improves) so
that every improvement also becomes a tm.checkpoint holding the COMPLETE artifact (model.pth + model.json).

Names (trainer key -> reported name):
    train_acc / train_loss / loss                 -> train/acc, train/loss   (mean over one optimizer step)
    train_auroc                                   -> dropped (see SKIP_TRAIN_KEYS)
    valid_acc / valid_auroc / valid_loss          -> val/acc, val/auroc, val/loss
    test_acc / test_auroc / test_loss             -> test/*   (the final scores come from test_predictions.csv, below)
    (lr, epoch)                                   -> train/lr, epoch
    avg_gate (always 0) and task_loss (= loss)    -> dropped

val/score is the task-agnostic objective, higher is better, defined as the metric the built-in selects its checkpoint on:
    ppi and sequence classification: val/acc (valid_acc, mode max)      regression: -val/loss (valid_loss, mode min)
val/loss is the cross-entropy for ppi and classification, and the mean squared error for regression.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import tm_track

OBJECTIVE = ("val/score", "max")
# train_auroc (the PPI model only) is computed per micro-batch: the batch size is 1, the metric state is reset right after
# that one label is logged, and AUROC needs both classes, so every value is undefined or meaningless, and the mean of the 16
# micro-batches of a step is not the AUROC of those 16 samples. The built-in never reported it (its logger is off). train/acc
# IS reported: the mean of 16 single-sample accuracies is the accuracy over those 16 samples. val/auroc is computed over
# the whole validation pass and is kept.
SKIP_TRAIN_KEYS = {"avg_gate", "task_loss", "train_auroc"}
VALID_NAMES = {"valid_acc": "val/acc", "valid_auroc": "val/auroc", "valid_loss": "val/loss"}


def val_score(task_subtype: str, metrics: Mapping[str, Any]) -> float | None:
    """The built-in's checkpoint-selection metric, oriented so higher is better."""
    if task_subtype == "regression":
        loss = tm_track._as_float(metrics.get("valid_loss"))
        return None if loss is None else -loss
    return tm_track._as_float(metrics.get("valid_acc"))


class Tracker:
    def __init__(self, *, task_subtype: str, total_steps: int, model_json: Mapping[str, Any],
                 sidecar: Mapping[str, Any], save_path: Path) -> None:
        self.task_subtype = task_subtype
        self.stride = tm_track.Stride(total_steps=total_steps, max_points=2000)
        self.best = tm_track.Best(*OBJECTIVE)
        self.model_json = dict(model_json)
        self.sidecar = dict(sidecar)
        self.save_path = Path(save_path)
        self.last_valid: dict[str, float] = {}
        self.checkpoints = 0
        self._step: int | None = None
        self._sums: dict[str, list[float]] = {}
        self._lr: float | None = None
        self._epoch: float | None = None

    # ------------------------------------------------------------------ the log_info replacement
    def on_info(self, model: Any, info: Mapping[str, Any]) -> None:
        keys = set(info)
        if any(k.startswith("valid_") for k in keys):
            self.flush()
            self._valid(model, info)
        elif any(k.startswith("test_") for k in keys):
            self.flush()  # the final test scores are logged from test_predictions.csv (see finish)
        else:
            self._train(model, info)

    def _train(self, model: Any, info: Mapping[str, Any]) -> None:
        step = int(model.step)
        if self._step is not None and step != self._step:
            self.flush()
        self._step = step
        for key, value in info.items():
            if key in SKIP_TRAIN_KEYS:
                continue
            name = "train/loss" if key == "loss" else f"train/{key[6:]}" if key.startswith("train_") else f"train/{key}"
            number = tm_track._as_float(value)
            if number is None:
                continue
            slot = self._sums.setdefault(name, [0.0, 0])
            if name == "train/loss" and slot[1] and key == "loss" and "train_loss" in info:
                continue  # regression reports the same loss under both keys: count it once
            slot[0] += number
            slot[1] += 1
        try:
            self._lr = float(model.lr_scheduler.get_last_lr()[0])
        except Exception:  # noqa: BLE001
            self._lr = None  # no scheduler value: report the losses without a learning rate
        self._epoch = float(getattr(model, "epoch", 0))

    def flush(self) -> None:
        """Report the mean of the micro-batches that share one optimizer step."""
        if self._step is None:
            return
        step, sums, lr, epoch = self._step, self._sums, self._lr, self._epoch
        self._step, self._sums = None, {}
        if not sums or not self.stride(step):
            return
        out = {name: total / count for name, (total, count) in sums.items() if count}
        if lr is not None:
            out["train/lr"] = lr
        if epoch is not None:
            out["epoch"] = epoch
        tm_track.log(out, step=step)

    def _valid(self, model: Any, info: Mapping[str, Any]) -> None:
        metrics = {VALID_NAMES.get(k, f"val/{k[6:]}"): v for k, v in info.items() if k.startswith("valid_")}
        score = val_score(self.task_subtype, info)
        if score is not None:
            metrics["val/score"] = score
        metrics["epoch"] = float(getattr(model, "epoch", 0))
        tm_track.log(metrics, step=int(model.step))
        self.last_valid = tm_track.numeric(metrics)

    # ------------------------------------------------------------------ checkpoint on a saved model
    def on_saved(self, model: Any) -> None:
        metrics = dict(self.last_valid)
        step = int(model.step)
        self.best.update(metrics, step)

        def write(path: Path) -> None:
            shutil.copyfile(self.save_path, path / "model.pth")
            (path / "model.json").write_text(json.dumps(self.model_json))

        tm_track.save_checkpoint(step, metrics, write, sidecar={**self.sidecar, **self.model_json})
        self.checkpoints += 1

    # ------------------------------------------------------------------ install
    def install(self) -> Tracker:
        """Patch the two DynamicsPLM methods (class level, so the model reloaded for the final test is covered)."""
        from model.abstract_model import AbstractModel

        tracker = self
        original_save = AbstractModel.save_checkpoint

        def log_info(self, info):  # replaces AbstractModel.log_info
            tracker.on_info(self, info)

        def save_checkpoint(self, save_info=None):
            original_save(self, save_info)
            tracker.on_saved(self)

        AbstractModel.log_info = log_info
        AbstractModel.save_checkpoint = save_checkpoint
        return self


def final_metrics(task_subtype: str, predictions_tsv: str | Path, classification_metrics: Callable[[str], Any]) -> dict[str, float]:
    """The held-out scores, computed from the trainer's test_predictions.csv (headerless TSV).

    Classification and PPI: accuracy, AUROC, AUPRC, precision, recall, F1 exactly as the built-in computes them
    (`classification_metrics_from_predictions`, which fed its model card). Regression: the built-in registered nothing
    (its trainer reports only the squared error), so Spearman, Pearson, R2, MSE and MAE are computed here from the
    prediction and label columns.
    """
    path = Path(predictions_tsv)
    if not path.is_file():
        return {}
    if task_subtype != "regression":
        raw = classification_metrics(str(path)) or {}
        names = {"test_accuracy": "test/acc", "test_auroc": "test/auroc", "test_auprc": "test/auprc",
                 "test_precision": "test/precision", "test_recall": "test/recall", "test_f1": "test/f1"}
        return {names[k]: float(v) for k, v in raw.items() if k in names}
    import numpy as np
    import pandas as pd

    df = pd.read_csv(path, sep="\t", header=None)
    if df.shape[1] < 4 or len(df) == 0:
        return {}
    pred = df.iloc[:, 2].to_numpy(dtype=float)
    true = df.iloc[:, 3].to_numpy(dtype=float)
    out = {"test/mse": float(np.mean((pred - true) ** 2)), "test/mae": float(np.mean(np.abs(pred - true)))}
    if len(df) >= 2:
        from scipy.stats import pearsonr, spearmanr

        if np.std(pred) > 0 and np.std(true) > 0:
            out["test/spearman"] = float(spearmanr(pred, true).correlation)
            out["test/pearson"] = float(pearsonr(pred, true)[0])
        ss_tot = float(np.sum((true - true.mean()) ** 2))
        if ss_tot > 0:
            out["test/r2"] = 1.0 - float(np.sum((true - pred) ** 2)) / ss_tot
    return out
