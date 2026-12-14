# Amharic POS Tagger — HMM + Viterbi

A first-order Hidden Markov Model part-of-speech tagger for Amharic, trained on the
WIC corpus and applied to GPAC. Estimation (counting + add-α smoothing) and Viterbi
decoding are implemented from scratch with NumPy; no HMM or tagging library is used.

## Setup

Python 3.10+.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Data

Place the raw corpora here (they are not modified by any script):

| File | Source |
|---|---|
| `data/raw/wic.vert.gz` | Amharic WIC Corpus, LINDAT: http://hdl.handle.net/11234/1-2593 |
| `data/raw/gpac/GPAC.txt` | GPAC (General-Purpose Amharic Corpus), extracted from `GPAC_tar.xz` |

## Reproduce every reported number

```bash
bash run_all.sh
```

One command, under a minute: preprocessing → tuning on validation → final model →
worked example → Viterbi self-check → test evaluation → GPAC tagging → error analysis.
All randomness uses one seed (`SEED = 42` in `src/config.py`); trained parameters are
saved to `models/`. Running it twice produces byte-identical data splits.

## Individual steps

| Task | Command | Main outputs |
|---|---|---|
| 1. Preprocessing | `python -m src.preprocess` | `data/processed/{train,val,test}.tsv`, `outputs/logs/preprocessing_log.txt`, `corpus_stats.csv`, `tag_inventory.csv` |
| 2. Tuning + training | `python -m src.tune` | `tuning.csv`, `tuning.png`, `models/`, `pi.csv`, `A_matrix.csv`, `A_heatmap.png`, `B_top_words.csv` |
| 3. Viterbi | `python -m src.viterbi` (self-check), `python -m src.worked_example` | `viterbi_trace_*.csv`, `viterbi_trellis.png`, `underflow_demo.csv` |
| 4. Tagger | `python -m app.tag_cli "..."` or `streamlit run app/tag_gui.py` | word/TAG output |
| 5. Evaluation | `python -m src.evaluate` | `results_summary.csv`, `per_tag_metrics.csv`, `confusion_matrix.png`, `significance.csv` |
| 6. GPAC | `python -m src.gpac extract` / `agreement` / `evaluate` | `data/gpac/*`, `gpac_*.csv` |
| 7. Error analysis | `python -m src.error_analysis` | `error_cause_summary.csv`, `error_examples.csv` |
| Extension | `python -m src.extension` | `extension_tuning.csv`, `extension_results.csv`, `extension_significance.csv`, `models_extension/` |

Tables are written to `outputs/tables/`, figures to `outputs/figures/`, logs to `outputs/logs/`.

### Tagger usage

```bash
python -m app.tag_cli "ኩባንያው ዘንድሮ ማዳበሪያ ያመርታል።"   # one line: word/TAG
python -m app.tag_cli --table "..."                      # one token per line + tag meaning
python -m app.tag_cli --file input.txt                   # a UTF-8 text file
python -m app.tag_cli                                    # interactive
python -m app.tag_cli --extended "..."                   # use the extended model
streamlit run app/tag_gui.py                             # browser GUI (model selector in the sidebar)
```

`*` (CLI) or a dashed red border (GUI) marks words unseen in training.

### GPAC manual evaluation

1. `python -m src.gpac extract` writes two blank sheets for a random sample of 20 sentences.
2. Two annotators fill in `data/gpac/gpac_manual_annotator_A.tsv` and `_B.tsv`
   independently, following `data/gpac/ANNOTATION_GUIDE.md`.
3. `python -m src.gpac agreement` reports Cohen's κ and writes the disagreements.
4. The resolved tags are saved as `data/gpac/gpac_manual_gold.tsv`.
5. `python -m src.gpac evaluate` scores the model against them.

Filled-in sheets are never overwritten by `extract` or `run_all.sh`.

## Results (test set, 20,177 tokens)

| Model | Accuracy | Known words | Unknown words | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| HMM + Viterbi (α = 0.001, k = 1) | 79.65% | 90.48% | 31.36% | 54.97% | 79.30% |
| Most-frequent-tag baseline | 81.83% | 91.07% | 40.61% | 58.18% | 81.03% |

The baseline is significantly better (McNemar χ² = 108.5, p ≈ 2×10⁻²⁵). Unknown words are
18.3% of test tokens but 59.5% of HMM errors; see the report for the analysis.
On GPAC, 37.8% of tokens are unknown to the model (vs 18.3% on WIC test).

### Extension: affix-based unknown-word classes

Unknown words are mapped to classes built from their affixes (e.g. `<UNK|pre=በ>`,
`<UNK|verb|pre=የ+ሚ|suf=ት>`, `<UNK|num>`) instead of one `<UNK>`, using the affix
inventories and analyzer of `amharic-morph` (`src/unknown_words.py`). Five variants × α × k
were compared on validation only; the chosen one (`morph`, α = 0.001, k = 1) was run on test once.

| Model (test) | Accuracy | Known words | Unknown words | Macro F1 |
|---|---|---|---|---|
| Most-frequent-tag baseline | 81.83% | 91.07% | 40.61% | 58.18% |
| HMM, single `<UNK>` | 79.65% | 90.48% | 31.36% | 54.97% |
| HMM + affix classes | **86.15%** | 90.53% | **66.59%** | **63.01%** |

Both differences are significant (McNemar: vs single `<UNK>` p ≈ 10⁻²²⁶; vs baseline p ≈ 10⁻⁸⁸).
The extended model is saved separately in `models_extension/`; the baseline model and its
results are unchanged.

## Key design decisions

- **Sentences:** WIC has no sentence markup; sentences end after `።`, `?` or `!`, with forced
  boundaries at titles and articles. No transition is counted across sentences
  (verified: counted transitions = tokens − sentences).
- **Split:** 80/10/10 by article (seeded), so no article contributes to two subsets.
- **Data fixes:** every repair is logged with its count in `preprocessing_log.txt`;
  54 sentences (0.8% of tokens) are dropped because a token's gold tags were unrecoverable.
- **Tags:** WIC's original 31 tags are kept unchanged.
- **Unknown words:** training words seen ≤ k times become `<UNK>` before counting.
- **Tuning:** α ∈ {1, 0.1, 0.01, 0.001} × k ∈ {1, 2}, chosen on validation only; the test
  set is read by `evaluate.py` alone.
- **Tokenization (raw text):** `src/tokenizer.py`, shared by the CLI, GUI and GPAC. It uses the
  normalizer and punctuation layers of `amharic-morph`, plus WIC conventions (brackets → `/`,
  `?` → `።`; WIC contains neither). WIC tokens are never re-split, only normalized.
- **Extension:** decided after the baseline HMM's test result exposed the unknown-word weakness;
  all its choices were made on validation, and it was evaluated on test once.
- **GPAC leakage:** GPAC contains the WIC corpus as a block at its end; sampling stops before
  it (`GPAC_SAMPLE_LIMIT_BYTES` in `config.py`).

## Libraries

Estimation and decoding: NumPy only. Data and plots: pandas, Matplotlib, Seaborn.
Metrics: scikit-learn. Also used, outside estimation and decoding: `amharic-morph`
(character normalization and punctuation splitting) and `streamlit` (GUI). The Ethiopic
font in `assets/fonts/` (Noto Sans Ethiopic, SIL Open Font License) is used only to draw
Amharic labels in figures.

## Project layout

```
src/        config, tokenizer, preprocess, hmm, tune, viterbi, worked_example,
            tagger, baseline, evaluate, gpac, error_analysis, unknown_words, extension
app/        tag_cli.py, tag_gui.py
data/       raw/ (input), processed/ (splits), gpac/ (GPAC outputs, annotation sheets)
models/     saved π, A, B and settings (baseline HMM)
models_extension/  the extended model
outputs/    tables/, figures/, logs/, test and GPAC predictions
run_all.sh  rebuilds everything
```