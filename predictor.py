"""Serve a DynamicsPLM model trained by this tool. Port of the built-in dynamicsplm-inference
(tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/run_dynamicsplm.py inference() lines 375-489).

The query sequences need BioEmu conformers like the training sequences did: upload a zip of BioEmu outputs, or one a3m file
per unique sequence (BioEmu then runs inline, minutes per sequence on a GPU). The task (PPI, classification or regression)
and the class list are read from model.json in the model directory.

Output `predictions.csv` (the built-in wrote a headerless TSV): one row per input row, with the columns the built-in had
named, plus `score`:
    ppi             name_1, name_2, prob_0, prob_1, label            score = prob_1
    classification  name, prob_0 .. prob_{k-1}, label                score = the predicted class's probability, plus predicted_class
    regression      name, protein_type, prediction, label            score = prediction
`label` is 0 unless a labelColumn is given (classes of a classifier, numbers for a regression model). `name` is row_<i> (row_<i>_a / row_<i>_b for pairs), i counting from 0 over the
rows that remained after empty ones were dropped.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import tamarind as tm

from job_inputs import get_text, read_inputs_json, resolve_file, resolve_file_list


@tm.predictor(
    gpu="L40S",
    memory="24Gi",
    task="score",
    inputs=[
        {"name": "csvFile", "type": "file", "extension": ["csv"], "required": True,
         "displayName": "Query Sequences", "descr": "CSV with the sequence(s) to predict for. Column shape must match the model's task (PPI: two protein columns; sequence property: one)."},
        {"name": "proteinAColumn", "type": "text", "required": False,
         "displayName": "Protein A Column", "descr": "PPI models: header of the first protein sequence column"},
        {"name": "proteinBColumn", "type": "text", "required": False,
         "displayName": "Protein B Column", "descr": "PPI models: header of the second protein sequence column"},
        {"name": "sequenceColumn", "type": "text", "required": False,
         "displayName": "Sequence Column", "descr": "Sequence property models: header of the protein sequence column"},
        {"name": "conformerZip", "type": "file", "extension": ["zip"], "required": False,
         "displayName": "Precomputed BioEmu Conformers (zip)", "descr": "A zip of BioEmu job outputs (batch_*.npz), one job per unique sequence in the CSV, matched by sequence. Provide this or the MSAs."},
        {"name": "a3mFiles", "type": "file", "extension": ["a3m"], "list": True, "required": False,
         "displayName": "Precomputed MSAs (one a3m per unique CSV sequence)", "descr": "Used when no conformer zip is given: BioEmu runs on these. Matched by the a3m's query sequence."},
        {"name": "conformers", "type": "number", "lowerBound": 1, "required": False,
         "displayName": "Conformers per Protein (K)", "descr": "Leave blank to use the K the model was trained with"},
        {"name": "labelColumn", "type": "text", "required": False,
         "displayName": "Label Column (optional)", "descr": "Optional: header of a column of true labels (the trained classes, or numbers for a regression model) to carry into the label column of the output"},
    ],
    outputs={"score": "number"},
)
class DynamicsPLMPredictor:
    def load(self, artifact_dir):
        weights = Path(artifact_dir)
        for name in ("model.pth", "model.json"):
            if not (weights / name).is_file():
                raise FileNotFoundError(f"{weights} is not a DynamicsPLM model directory: missing {name}")
        self.weights = weights
        self.metadata = json.loads((weights / "model.json").read_text())
        if self.metadata.get("task") not in ("ppi", "property"):
            raise ValueError(f"model.json names an unknown task: {self.metadata.get('task')!r}")

    def predict(self, inputs: dict[str, Any]):
        import dplm_run

        values = dict(inputs or {})
        if not values:
            values = read_inputs_json()
        task = self.metadata["task"]
        csv_path = resolve_file("csvFile", values, extensions=("csv",))
        if csv_path is None:
            raise FileNotFoundError("no input CSV: the csvFile input was not supplied")

        if task == "ppi":
            a, b = get_text("proteinAColumn", values), get_text("proteinBColumn", values)
            if not a or not b:
                raise ValueError("this is a PPI model: proteinAColumn and proteinBColumn are required")
            required = [a, b]
        else:
            s = get_text("sequenceColumn", values)
            if not s:
                raise ValueError("this is a sequence property model: sequenceColumn is required")
            required = [s]
        label_col = get_text("labelColumn", values)
        df = dplm_run.read_label_csv(csv_path, required + ([label_col] if label_col else []))
        df = df.dropna(subset=required)
        if task == "ppi":
            df = df.rename(columns={a: "sequence_a", b: "sequence_b"})
        else:
            df = df.rename(columns={s: "sequence"})
        df = df.reset_index(drop=True)

        k = dplm_run.inference_k(self.metadata, get_text("conformers", values) or None)
        work = Path(os.environ.get("DPLM_WORKDIR") or tempfile.mkdtemp(prefix="dplm-pred-"))
        try:
            zip_path = resolve_file("conformerZip", values, extensions=("zip",))
            a3m = resolve_file_list("a3mFiles", values)
            conformer_dirs = dplm_run.extract_conformer_zip(zip_path, work / "conformers") if zip_path else None
            a3m_dir = dplm_run.stage_a3m(a3m, work / "msas") if a3m and not conformer_dirs else None
            rows, _info = dplm_run.predict_frame(
                df, self.metadata, self.weights / "model.pth", work, k_conformers=k,
                conformer_dirs=conformer_dirs, a3m_dir=a3m_dir, label_column=label_col,
            )
        finally:
            if not os.environ.get("DPLM_WORKDIR"):
                shutil.rmtree(work, ignore_errors=True)
        if len(rows) != len(df):
            raise RuntimeError(f"the trainer wrote {len(rows)} prediction rows for {len(df)} input rows")
        for row, (_, source) in zip(rows, df.iterrows()):
            if task == "ppi":
                row["sequence_a"], row["sequence_b"] = source["sequence_a"], source["sequence_b"]
            else:
                row["sequence"] = source["sequence"]
        return rows
