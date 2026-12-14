from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────
# Resolve everything from the project root, so scripts work no matter
# which directory they are launched from.
ROOT = Path(__file__).resolve().parent.parent

RAW_WIC = ROOT / "data" / "raw" / "wic.vert.gz"
RAW_GPAC_DIR = ROOT / "data" / "raw" / "gpac"

PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_FILE = PROCESSED_DIR / "train.tsv"
VAL_FILE = PROCESSED_DIR / "val.tsv"
TEST_FILE = PROCESSED_DIR / "test.tsv"

GPAC_DIR = ROOT / "data" / "gpac"
MODELS_DIR = ROOT / "models"

OUTPUTS_DIR = ROOT / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Font with Ethiopic glyphs for figures (Noto Sans Ethiopic, SIL Open Font
# License). matplotlib's default font has no Amharic letters.
ETHIOPIC_FONT = ROOT / "assets" / "fonts" / "NotoSansEthiopic-Regular.ttf"

# ── Reproducibility ───────────────────────────────────────────────────────
# One seed for everything random (the article shuffle in the split).
SEED = 42

# ── Data split (spec 3.2): shares of ARTICLES, not sentences ──────────────
TRAIN_SHARE = 0.80
VAL_SHARE = 0.10
# test share is whatever is left (0.10)

# ── Sentence segmentation ─────────────────────────────────────────────────
# WIC has no sentence markup, so a sentence ends after one of these
# tokens. ። is the Amharic full stop; ? and ! are rare but unambiguous.
SENTENCE_END_TOKENS = {"።", "?", "!"}

# ── Character normalization ───────────────────────────────────────────────
# Unify homophone letters (ሐ/ሀ, ሠ/ሰ, ዐ/አ, ፀ/ጸ...) with amharic-morph.
# WIC is already almost normalized; GPAC is not, so this keeps the two
# corpora spelled the same way.
NORMALIZE = True

# ── Model settings, tuned on the VALIDATION set only (spec 4, Task 2) ─────
ALPHA_CANDIDATES = [1.0, 0.1, 0.01, 0.001]  # add-alpha smoothing
K_CANDIDATES = [1, 2]  # words with count <= k become <UNK>

UNK = "<UNK>"

# ── Extension: affix-based unknown-word classes (src/extension.py) ────────
# Kept apart from the baseline model so the baseline results never change.
MODELS_EXT_DIR = ROOT / "models_extension"
UNK_MODE_CANDIDATES = ["single", "prefix", "suffix", "prefix+suffix", "morph"]

# ── GPAC application (Task 6) ─────────────────────────────────────────────
GPAC_FILE = RAW_GPAC_DIR / "GPAC.txt"  # one 1 GB line, no line breaks
# GPAC contains the WIC corpus itself as one block at the very end (first
# verbatim WIC match at byte 1,060,348,373; none before it). Sampling stops
# well before that, so no GPAC sentence can be a WIC sentence.
GPAC_SAMPLE_LIMIT_BYTES = 1_059_000_000
GPAC_N_SENTENCES = 500
GPAC_N_MANUAL = 20  # sentences for manual tagging
GPAC_MIN_TOKENS = 4
GPAC_MAX_TOKENS = 60  # longer = run-on with a missing full stop
GPAC_MIN_AMHARIC_SHARE = 0.8  # share of word tokens written in fidel
