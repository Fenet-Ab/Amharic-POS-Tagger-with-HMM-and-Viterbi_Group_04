
import csv
import random
import re
import sys
from collections import Counter

import numpy as np

from src import config
from src.tagger import TAG_DESCRIPTIONS, load_model, split_sentences
from src.tokenizer import tokenize_raw
from src.viterbi import viterbi


GPAC_DIR = config.GPAC_DIR
AUTO_FILE = GPAC_DIR / "gpac_auto_tagged.tsv"
AUTO_EXT_FILE = GPAC_DIR / "gpac_auto_tagged_extension.tsv"
SENT_FILE = GPAC_DIR / "gpac_sentences.tsv"
SHEET_A = GPAC_DIR / "gpac_manual_annotator_A.tsv"
SHEET_B = GPAC_DIR / "gpac_manual_annotator_B.tsv"
DISAGREE_FILE = GPAC_DIR / "gpac_disagreements.tsv"
GOLD_FILE = GPAC_DIR / "gpac_manual_gold.tsv"


def available_models():
    """(name, model) pairs: the baseline HMM, plus the extended one if trained."""
    from src.hmm import HMM

    models = [("HMM, single <UNK>", load_model())]
    if (config.MODELS_EXT_DIR / "params.npz").exists():
        ext = HMM.load(config.MODELS_EXT_DIR)
        models.append((f"HMM + affix classes ({ext.unk_mode})", ext))
    return models


FIDEL = re.compile(r"[ሀ-፟፩-፿]")
WINDOW_BYTES = 6000


def tsv_writer(f):
    return csv.writer(
        f,
        delimiter="\t",
        quoting=csv.QUOTE_NONE,
        escapechar=None,
        quotechar=None,
        lineterminator="\n",
    )


def ensure_output_dirs():
    """Create output directories if they do not already exist."""
    GPAC_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# ── 1. Selection and segmentation ─────────────────────────────────────────


def select_sentences(log):
    """
    Random windows over GPAC (before the WIC block); from each window take the
    first COMPLETE sentence (the window's first and last pieces are cut off).
    """
    rng = random.Random(config.SEED)
    seen, chosen = set(), []
    with open(config.GPAC_FILE, "rb") as f:
        while len(chosen) < config.GPAC_N_SENTENCES:
            offset = rng.randrange(0, config.GPAC_SAMPLE_LIMIT_BYTES - WINDOW_BYTES)
            f.seek(offset)
            text = f.read(WINDOW_BYTES).decode("utf-8", errors="ignore")
            log["windows read"] += 1

            sentences = split_sentences(tokenize_raw(text))
            if len(sentences) < 3:
                log["rejected: no complete sentence in window"] += 1
                continue
            sent = sentences[1]  # [0] and [-1] may be partial

            words = [
                t
                for t in sent
                if t not in config.SENTENCE_END_TOKENS
                and not re.fullmatch(r"[^\w]+", t)
            ]
            if not (config.GPAC_MIN_TOKENS <= len(sent) <= config.GPAC_MAX_TOKENS):
                log[
                    f"rejected: length outside {config.GPAC_MIN_TOKENS}-{config.GPAC_MAX_TOKENS} tokens"
                ] += 1
                continue
            if (
                not words
                or sum(bool(FIDEL.search(w)) for w in words) / len(words)
                < config.GPAC_MIN_AMHARIC_SHARE
            ):
                log["rejected: under 80% Amharic words"] += 1
                continue
            key = " ".join(sent)
            if key in seen:
                log["rejected: duplicate sentence"] += 1
                continue
            seen.add(key)
            chosen.append((offset, sent))
            log["accepted"] += 1
    return chosen


def _flatten_tags(chosen, hmm):
    for _, sent in chosen:
        yield from viterbi(sent, hmm)


# ── extract: select, tag, report, write annotation sheets ─────────────────


def extract():
    if not config.GPAC_FILE.exists():
        sys.exit(f"error: put GPAC.txt in {config.RAW_GPAC_DIR}/")

    ensure_output_dirs()

    log = Counter()
    chosen = select_sentences(log)

    if not chosen:
        sys.exit("error: no sentences were selected from GPAC")

    hmm = load_model()

    # 2 + 3: tag with the saved model; tokenization already done by tokenize_raw.
    tagged = []
    with (
        open(SENT_FILE, "w", encoding="utf-8", newline="") as fs,
        open(AUTO_FILE, "w", encoding="utf-8", newline="") as fa,
    ):
        ws, wa = tsv_writer(fs), tsv_writer(fa)
        ws.writerow(["sent_id", "gpac_byte_offset", "n_tokens", "sentence"])
        wa.writerow(["sent_id", "word", "predicted_tag", "unknown"])
        for sid, (offset, sent) in enumerate(chosen, 1):
            tags = viterbi(sent, hmm)
            ws.writerow([sid, offset, len(sent), " ".join(sent)])
            for w, t in zip(sent, tags):
                unk = hmm.is_unknown(w)
                wa.writerow([sid, w, t, int(unk)])
                tagged.append((sid, w, t, unk))

    # 4: unknown words.
    n = len(tagged)

    if n == 0:
        sys.exit("error: no tokens were generated")

    unk_tokens = [w for _, w, _, u in tagged if u]
    unk_types = Counter(unk_tokens)

    if not config.TEST_FILE.exists():
        sys.exit(f"error: WIC test file not found: {config.TEST_FILE}")

    test_tags = Counter(
        l.rstrip("\n").split("\t")[3]
        for l in open(config.TEST_FILE, encoding="utf-8").readlines()[1:]
        if len(l.rstrip("\n").split("\t")) > 3
        and l.rstrip("\n").split("\t")[3]
    )

    gpac_tags = Counter(t for _, _, t, _ in tagged)

    total_test = sum(test_tags.values())

    if total_test == 0:
        sys.exit("error: no gold tags found in the WIC test file")

    with open(
        config.TABLES_DIR / "gpac_unknown_words.csv", "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(["word", "count_in_sample"])
        w.writerows(unk_types.most_common())

    with open(
        config.TABLES_DIR / "gpac_vs_wic_tag_distribution.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow(["tag", "gpac_predicted_pct", "wic_test_gold_pct"])
        for t in sorted(set(test_tags) | set(gpac_tags), key=lambda t: -gpac_tags[t]):
            w.writerow(
                [
                    t,
                    round(100 * gpac_tags[t] / n, 2),
                    round(100 * test_tags[t] / total_test, 2),
                ]
            )

    # Extension: the same sentences tagged by the extended model (separate file).
    ext_line = ""
    models = available_models()

    if len(models) > 1:
        ext_name, ext = models[1]
        n_class = 0

        with open(AUTO_EXT_FILE, "w", encoding="utf-8", newline="") as fe:
            we = tsv_writer(fe)
            we.writerow(["sent_id", "word", "predicted_tag", "unknown", "unk_class"])
            ext_tags = Counter()

            for sid, (offset, sent) in enumerate(chosen, 1):
                for w, t in zip(sent, viterbi(sent, ext)):
                    unk = ext.is_unknown(w)
                    cls = (
                        ext.unk_classes[ext.word_id(w) - len(ext.vocab)] if unk else ""
                    )
                    n_class += unk and cls != config.UNK
                    ext_tags[t] += 1
                    we.writerow([sid, w, t, int(unk), cls])

        changed = sum(
            1 for (_, _, t, _), t2 in zip(tagged, _flatten_tags(chosen, ext)) if t != t2
        )

        class_pct = (
            100 * n_class / len(unk_tokens)
            if unk_tokens
            else 0.0
        )

        ext_line = (
            f"extended model: {n_class} of {len(unk_tokens)} unknown tokens fall into an affix class "
            f"({class_pct:.1f}%); it changes {changed} of {n} tags "
            f"({100 * changed / n:.1f}%) -> {AUTO_EXT_FILE.name}"
        )

    # 5: blank annotation sheets for a random sample.
    if not (0 <= config.GPAC_N_MANUAL <= len(chosen)):
        sys.exit(
            f"error: GPAC_N_MANUAL must be between 0 and {len(chosen)}"
        )

    manual_ids = sorted(
        random.Random(config.SEED + 1).sample(
            range(1, len(chosen) + 1), config.GPAC_N_MANUAL
        )
    )

    for path in (SHEET_A, SHEET_B):
        # Never overwrite a sheet someone has started filling in.
        if path.exists() and any(
            line.rstrip("\n").split("\t")[3:4] not in ([], [""])
            for line in open(path, encoding="utf-8").readlines()[1:]
        ):
            print(
                f"kept {path.name}: it already contains tags (delete it to regenerate)"
            )
            continue

        with open(path, "w", encoding="utf-8", newline="") as f:
            w = tsv_writer(f)
            w.writerow(["sent_id", "token_id", "word", "gold_tag"])
            for sid in manual_ids:
                for i, word in enumerate(chosen[sid - 1][1], 1):
                    w.writerow([sid, i, word, ""])

    with open(config.LOGS_DIR / "gpac_selection_log.txt", "w", encoding="utf-8") as f:
        f.write(
            f"GPAC selection (seed={config.SEED}, sampled bytes 0..{config.GPAC_SAMPLE_LIMIT_BYTES:,}, "
            f"window={WINDOW_BYTES} bytes)\n\n"
        )
        f.writelines(f"{log[k]:>7}  {k}\n" for k in sorted(log))
        f.write(f"\nmanual sample sent_ids: {manual_ids}\n")

    lengths = [len(s) for _, s in chosen]

    with open(config.LOGS_DIR / "gpac_selection_log.txt", encoding="utf-8") as f:
        print(f.read())

    print(
        f"sentences: {len(chosen)}, tokens: {n}, length min/median/max: "
        f"{min(lengths)}/{int(np.median(lengths))}/{max(lengths)}"
    )

    unknown_pct = 100 * len(unk_tokens) / n

    print(
        f"unknown to the model: {len(unk_tokens)} tokens ({unknown_pct:.2f}%), "
        f"{len(unk_types)} types   [WIC test: 18.32%]"
    )

    print("most frequent unknown words:", [w for w, _ in unk_types.most_common(15)])

    print("\npredicted tag share, GPAC vs WIC test gold (biggest differences):")

    diffs = sorted(
        set(test_tags) | set(gpac_tags),
        key=lambda t: -abs(gpac_tags[t] / n - test_tags[t] / total_test),
    )

    for t in diffs[:8]:
        print(
            f"  {t:6} GPAC {100 * gpac_tags[t] / n:5.2f}%   WIC test {100 * test_tags[t] / total_test:5.2f}%"
        )

    if ext_line:
        print("\n" + ext_line)

    print(
        f"\nannotation sheets: {SHEET_A.name}, {SHEET_B.name} "
        f"({config.GPAC_N_MANUAL} sentences, "
        f"{sum(len(chosen[i - 1][1]) for i in manual_ids)} tokens each)"
    )


# ── agreement between annotators ──────────────────────────────────────────


def read_sheet(path):
    rows = {}

    if not path.exists():
        sys.exit(f"error: annotation sheet not found: {path}")

    with open(path, encoding="utf-8") as f:
        next(f, None)

        for line_number, line in enumerate(f, start=2):
            parts = line.rstrip("\n").split("\t")

            if len(parts) < 4:
                sys.exit(
                    f"error: malformed annotation row in {path.name} "
                    f"at line {line_number}"
                )

            try:
                sid, tid = int(parts[0]), int(parts[1])
            except ValueError:
                sys.exit(
                    f"error: invalid sentence/token ID in {path.name} "
                    f"at line {line_number}"
                )

            word = parts[2]
            tag = parts[3].strip().upper()

            key = (sid, tid)

            if key in rows:
                sys.exit(
                    f"error: duplicate token {key} in {path.name}"
                )

            rows[key] = (word, tag)

    if not rows:
        sys.exit(f"error: no annotation rows found in {path.name}")

    return rows


def check_tags(rows, name):
    valid = set(TAG_DESCRIPTIONS)
    empty = [k for k, (_, t) in rows.items() if not t]
    bad = [(k, t) for k, (_, t) in rows.items() if t and t not in valid]

    if empty or bad:
        sys.exit(f"error in {name}: {len(empty)} empty tags, invalid tags: {bad[:10]}")


def cohen_kappa(a, b):
    n = len(a)

    if n == 0:
        sys.exit("error: cannot calculate agreement with zero annotations")

    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[t] * cb[t] for t in set(ca) | set(cb)) / (n * n)

    # When both annotators use only one identical tag, agreement is perfect.
    if p_e == 1:
        return p_o, 1.0 if p_o == 1 else 0.0

    return p_o, (p_o - p_e) / (1 - p_e)


def agreement():
    ensure_output_dirs()

    A, B = read_sheet(SHEET_A), read_sheet(SHEET_B)
    check_tags(A, SHEET_A.name)
    check_tags(B, SHEET_B.name)

    if A.keys() != B.keys():
        sys.exit("error: the two sheets do not contain the same tokens")

    keys = sorted(A)

    word_mismatches = [
        k for k in keys if A[k][0] != B[k][0]
    ]

    if word_mismatches:
        sys.exit(
            f"error: words differ between annotation sheets "
            f"for tokens: {word_mismatches[:10]}"
        )

    p_o, kappa = cohen_kappa(
        [A[k][1] for k in keys],
        [B[k][1] for k in keys],
    )

    diff = [k for k in keys if A[k][1] != B[k][1]]

    with open(DISAGREE_FILE, "w", encoding="utf-8", newline="") as f:
        w = tsv_writer(f)
        w.writerow(["sent_id", "token_id", "word", "tag_A", "tag_B"])

        for k in diff:
            w.writerow([k[0], k[1], A[k][0], A[k][1], B[k][1]])

    with open(
        config.TABLES_DIR / "gpac_agreement.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow(["tokens", "observed_agreement", "cohen_kappa", "disagreements"])
        w.writerow([len(keys), round(p_o, 4), round(kappa, 4), len(diff)])

    print(
        f"tokens: {len(keys)}  observed agreement: {100 * p_o:.2f}%  Cohen's kappa: {kappa:.3f}"
    )

    print(f"{len(diff)} disagreements written to {DISAGREE_FILE.name}")

    print(
        f"Resolve them, then save the final tags as {GOLD_FILE.name} "
        f"(same columns as the annotation sheets)."
    )


# ── evaluation against the resolved gold sample ───────────────────────────


def evaluate():
    """Score every available model (baseline HMM, extended HMM) on the gold sample."""
    from sklearn.metrics import precision_recall_fscore_support

    ensure_output_dirs()

    if not GOLD_FILE.exists():
        sys.exit(
            f"error: {GOLD_FILE} not found (copy a resolved annotation sheet to it)"
        )

    gold_rows = read_sheet(GOLD_FILE)
    check_tags(gold_rows, GOLD_FILE.name)

    models = available_models()
    base_hmm = models[0][1]

    by_sent = {}

    for (sid, tid), (word, tag) in sorted(gold_rows.items()):
        by_sent.setdefault(sid, []).append((word, tag))

    words, gold, preds = [], [], {name: [] for name, _ in models}

    for sid, sent in by_sent.items():
        ws = [w for w, _ in sent]

        words += [(sid, w) for w in ws]
        gold += [t for _, t in sent]

        for name, m in models:
            preds[name] += viterbi(ws, m)

    if not gold:
        sys.exit("error: gold annotation file contains no tokens")

    g = np.array(gold)
    u = np.array([base_hmm.is_unknown(w) for _, w in words])

    # Predictions file: baseline columns first (read by error_analysis.py),
    # the extended model's predictions after them.
    with open(
        config.OUTPUTS_DIR / "predictions_gpac_manual.tsv",
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        w = tsv_writer(f)

        w.writerow(
            ["sent_id", "word", "gold", "hmm", "unknown_to_hmm"]
            + (["hmm_extended"] if len(models) > 1 else [])
        )

        for i, (sid, word) in enumerate(words):
            w.writerow(
                [sid, word, gold[i], preds[models[0][0]][i], int(u[i])]
                + ([preds[models[1][0]][i]] if len(models) > 1 else [])
            )

    results = []

    for name, _ in models:
        pred = preds[name]
        p = np.array(pred)
        labels = sorted(set(gold) | set(pred))

        _, _, f_macro, _ = precision_recall_fscore_support(
            gold, pred, labels=labels, average="macro", zero_division=0
        )

        _, _, f_w, _ = precision_recall_fscore_support(
            gold, pred, labels=labels, average="weighted", zero_division=0
        )

        known_accuracy = (
            float(np.mean(p[~u] == g[~u]))
            if (~u).any()
            else ""
        )

        unknown_accuracy = (
            float(np.mean(p[u] == g[u]))
            if u.any()
            else ""
        )

        results.append(
            {
                "model": name,
                "sentences": len(by_sent),
                "tokens": len(gold),
                "unknown_pct": round(100 * u.mean(), 2),
                "accuracy": round(float(np.mean(g == p)), 4),
                "known_word_accuracy": (
                    round(known_accuracy, 4)
                    if known_accuracy != ""
                    else ""
                ),
                "unknown_word_accuracy": (
                    round(unknown_accuracy, 4)
                    if unknown_accuracy != ""
                    else ""
                ),
                "macro_f1": round(f_macro, 4),
                "weighted_f1": round(f_w, 4),
            }
        )

    with open(
        config.TABLES_DIR / "gpac_manual_results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    print(
        f"GPAC manual sample: {len(by_sent)} sentences, {len(gold)} tokens, "
        f"{100 * u.mean():.1f}% unknown"
    )

    for r in results:
        known = (
            f"{100 * r['known_word_accuracy']:.2f}%"
            if r["known_word_accuracy"] != ""
            else "N/A"
        )

        unknown = (
            f"{100 * r['unknown_word_accuracy']:.2f}%"
            if r["unknown_word_accuracy"] != ""
            else "N/A"
        )

        print(
            f"  {r['model']:32} accuracy {100 * r['accuracy']:.2f}%  "
            f"(known {known}, unknown {unknown})  "
            f"macro F1 {100 * r['macro_f1']:.2f}%  weighted F1 {100 * r['weighted_f1']:.2f}%"
        )


if __name__ == "__main__":
    commands = {"extract": extract, "agreement": agreement, "evaluate": evaluate}

    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("usage: python -m src.gpac [extract | agreement | evaluate]")

    commands[sys.argv[1]]()
