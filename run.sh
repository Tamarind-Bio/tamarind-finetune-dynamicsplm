#!/bin/bash
# Runs under set -u. The same script serves training and prediction: the SDK reads TAMARIND_MODE=predict and
# @tm.training_run then serves the trained model (predictor.py) instead of training one.
# Every declared input has a fallback here; train.py reads them from the environment.
set -euo pipefail
cd /app
for name in taskType csvFile labelColumn proteinAColumn proteinBColumn sequenceColumn splitColumn conformerZip msaFiles; do
  export "$name=${!name:-}"
done
export taskType="${taskType:-ppi}"
python train.py
