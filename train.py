"""DynamicsPLM fine-tuning (SaProt-650M fused with BioEmu conformer dynamics). Port of the built-in dynamicsplm-finetune
(tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/run_dynamicsplm.py, dynamicsplm_utils.py,
get_inputs.py dynamicsplm_finetune), reporting through tm_track.

    python train.py          # on the platform: trains. With TAMARIND_MODE=predict: serves the trained model through
                             # predictor.py (the SDK switches inside @tm.training_run).
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import tamarind as tm

import tm_track
from job_inputs import get_text, resolve_file, resolve_file_list


@tm.training_run(
    gpu="L40S",
    memory="48Gi",
    cpu=3,
    timeout_hours=24,
    hyperparameters={
        "epochs": tm.Int(20, 1, 20, description="Number of training epochs (capped at 20 so a default run fits 24 hours)"),
        "learningRate": tm.Float(2.0e-5, description="Initial learning rate for AdamW"),
        "conformers": tm.Int(10, 1, description="Conformers per protein (K): BioEmu samples per protein for the dynamic embedding layer. Paper default: 10"),
        "validationSplit": tm.Float(0.0, 0.0, 0.4, description="Fraction held out for validation (and, with Test Split at 0, the same for test). At 0 every row trains and metrics are measured on training data"),
        "testSplit": tm.Float(0.0, 0.0, 0.4, description="Fraction held out as the test set; 0 makes it the size of the validation set. Ignored with a split column"),
        "classWeighting": tm.Choice("off", ["off", "balanced"], description="'balanced' upweights rarer classes (classification and PPI)"),
    },
    objective=("val/score", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/score"},
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "val/auroc"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "distribution", "metric": "val/score"},
        {"type": "scatter", "metric": "val/score", "x": "learningRate"},
    ],
)
def main():
    hp = tm.hyperparameters()

    import dplm_run
    from dplm_tracking import Tracker, final_metrics

    csv_path = resolve_file("csvFile", extensions=("csv",))
    if csv_path is None:
        raise FileNotFoundError("no training CSV: the csvFile input was not supplied")
    zips = resolve_file("conformerZip", extensions=("zip",))
    params = dplm_run.TrainParams(
        task=get_text("taskType", default="ppi"),
        csv_path=csv_path,
        **{attr: get_text(field) for field, (_, attr) in dplm_run.COLUMN_FIELDS.items()},  # every column field, from the one list
        epochs=int(hp["epochs"]),
        learning_rate=float(hp["learningRate"]),
        conformers=int(hp["conformers"]),
        validation_split=float(hp["validationSplit"]),
        test_split=float(hp["testSplit"]),
        class_weighting=str(hp["classWeighting"]).lower(),
        conformer_zip=zips,
        a3m_files=resolve_file_list("msaFiles"),
    )
    if not params.label_column:
        raise ValueError("labelColumn is required (the CSV header of the label column)")

    work = Path(os.environ.get("DPLM_WORKDIR") or tempfile.mkdtemp(prefix="dplm-"))
    out = work / "out"
    holder = {}

    def log_datasets(train_df, valid_df, test_df, key, held_out):
        # With validationSplit 0 and no split column the three sets are the same rows (as in the built-in).
        for frame, role in ((train_df, "train"), (valid_df, "validation"), (test_df, "test")):
            tm_track.log_dataset_safe(frame, role=role, key=key)

    def install(info):
        # The only pretrained weights this run finetunes (DPLM_BASE_DIR); the BioEmu checkpoint the dynamic
        # embedding reads is frozen, so it is not the base model.
        tm.base_model("westlake-repl/SaProt_650M_AF2")
        sys.path.insert(0, dplm_run.D.DYNAMICSPLM_DIR)
        total_steps = params.epochs * max(1, -(-info["n_train"] // 16))  # batch size 1, accumulate_grad_batches 16
        holder["tracker"] = Tracker(
            task_subtype=info["task_subtype"],
            total_steps=total_steps,
            model_json=info["model_json"],
            sidecar={"tool": "dynamicsplm-finetune", "format": 1, "heldOut": bool(info["held_out"]),
                     "epochs": params.epochs, "learningRate": params.learning_rate,
                     "validationSplit": params.validation_split, "testSplit": params.test_split},
            save_path=info["save_path"],
        ).install()

    try:
        result = dplm_run.finetune(params, work, out, log_datasets=log_datasets, install_tracking=install)
        tracker = holder["tracker"]
        tracker.flush()
        if tracker.checkpoints == 0:
            raise RuntimeError("training finished without recording a checkpoint (no validation improved)")
        scores = final_metrics(result["task_subtype"], result["predictions"], dplm_run.D.classification_metrics_from_predictions)
        tm_track.log_final(scores, best_step=tracker.best.step)
        tm_track.log({"final/held_out": 1.0 if result["held_out"] else 0.0})
    finally:
        if not os.environ.get("DPLM_WORKDIR"):
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
