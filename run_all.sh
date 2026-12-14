#!/usr/bin/env bash
# Rebuild every reported number from the raw corpora, in dependency order.
# Run from the project root:   bash run_all.sh
#
# Needs: data/raw/wic.vert.gz  and  data/raw/gpac/GPAC.txt
# Manual GPAC steps (agreement, evaluate) run only once the sheets are filled in.
set -euo pipefail
cd "$(dirname "$0")"

step() { echo; echo "=== $* ==="; }

step "Task 1: preprocess WIC, split by article"
python -m src.preprocess

step "Tasks 2+3: tune alpha and k on validation, retrain the final model"
python -m src.tune

step "Task 3: worked Viterbi example + underflow demo (final model)"
python -m src.worked_example

step "Task 3: Viterbi self-check against brute force"
python -m src.viterbi

step "Task 5: test-set evaluation (HMM vs baseline)"
python -m src.evaluate

step "Extension: affix-based unknown-word classes (tuned on validation, test once)"
python -m src.extension

step "Task 6: GPAC selection, tagging, unknown words, annotation sheets"
python -m src.gpac extract

if [[ -f data/gpac/gpac_manual_gold.tsv ]]; then
    step "Task 6: annotator agreement and evaluation on the manual sample"
    python -m src.gpac agreement
    python -m src.gpac evaluate
else
    echo
    echo "(GPAC manual evaluation skipped: data/gpac/gpac_manual_gold.tsv not created yet)"
fi

step "Task 7: error analysis (WIC test, plus GPAC if evaluated)"
python -m src.error_analysis

echo
echo "Done. Tables: outputs/tables/   Figures: outputs/figures/   Logs: outputs/logs/"