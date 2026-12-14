import csv
from collections import Counter, defaultdict

from src import config
from src.hmm import HMM
from src.preprocess import load_split
from src.viterbi import viterbi

RARE_TAG_LIMIT = 100  # gold tag with fewer training tokens = "rare"
TRIGRAM_MIN_CONTEXT = 5  # trust a 2-tag context only if seen this often
MAX_EXAMPLES = 15  # per cause, shortest sentences first
ALPHAS_COMPARED = (1.0, 0.1)  # against the chosen alpha (from Task 2)


def mark(words, i):
    """Sentence with the target word in [[ ]]."""
    return " ".join(f"[[{w}]]" if j == i else w for j, w in enumerate(words))


def main():
    train = load_split(config.TRAIN_FILE)
    test = load_split(config.TEST_FILE)
    hmm = HMM.load()

    # ── Training-set statistics used as evidence ─────────────────────────
    word_tags = defaultdict(Counter)
    tag_freq = Counter()
    bigram, trigram = Counter(), Counter()
    ctx1, ctx2 = Counter(), Counter()
    for s in train:
        tags = [t for _, t in s]
        for w, t in s:
            word_tags[w][t] += 1
            tag_freq[t] += 1
        for a, b in zip(tags, tags[1:]):
            bigram[a, b] += 1
            ctx1[a] += 1
        for a, b, c in zip(tags, tags[1:], tags[2:]):
            trigram[a, b, c] += 1
            ctx2[a, b] += 1

    # Same model with other alphas, for the smoothing cause (Task 2 values).
    others = {a: HMM.fit(train, k=hmm.k).smooth(a) for a in ALPHAS_COMPARED}

    # ── Tag the test set and inspect every error ─────────────────────────
    examples = defaultdict(list)
    counts = Counter()
    n_errors = 0
    alpha_flips = Counter()

    for sid, sent in enumerate(test):
        words = [w for w, _ in sent]
        gold = [t for _, t in sent]
        pred = viterbi(words, hmm)
        alt = {a: viterbi(words, m) for a, m in others.items()}

        for i, (w, g, p) in enumerate(zip(words, gold, pred)):
            # Smoothing: does the outcome change with alpha? (count both ways)
            for a, ap in alt.items():
                if (ap[i] == g) != (p == g):
                    alpha_flips[
                        (
                            a,
                            "chosen right, other wrong"
                            if p == g
                            else "chosen wrong, other right",
                        )
                    ] += 1

            if g == p:
                continue
            n_errors += 1
            base = {
                "source": "WIC test",
                "sent": sid,
                "pos": i,
                "word": w,
                "gold": g,
                "pred": p,
                "sentence": mark(words, i),
                "length": len(words),
            }

            def add(cause, evidence):
                counts[cause] += 1
                examples[cause].append({**base, "cause": cause, "evidence": evidence})

            unknown = hmm.is_unknown(w)
            seen = sum(word_tags[w].values())

            # 1. ambiguous known word
            if not unknown and len(word_tags[w]) > 1:
                dist = ", ".join(f"{t} {c}" for t, c in word_tags[w].most_common(4))
                add("1 ambiguous word", f"training tags: {dist}")

            # 2. unknown word
            if unknown:
                why = (
                    "never seen in training"
                    if seen == 0
                    else f"seen {seen}x in training (<= k={hmm.k}, mapped to <UNK>)"
                )
                add("2 unknown word", why)

            # 4. rare gold tag
            if tag_freq[g] < RARE_TAG_LIMIT:
                add("4 rare tag", f"gold tag {g} has {tag_freq[g]} training tokens")

            # 5. first-order limit: given the GOLD previous two tags, a
            #    second-order model prefers the gold tag, a first-order one does not.
            if i >= 2:
                t2, t1 = gold[i - 2], gold[i - 1]
                if ctx2[t2, t1] >= TRIGRAM_MIN_CONTEXT and ctx1[t1] > 0:
                    tri_g = trigram[t2, t1, g] / ctx2[t2, t1]
                    tri_p = trigram[t2, t1, p] / ctx2[t2, t1]
                    bi_g = bigram[t1, g] / ctx1[t1]
                    bi_p = bigram[t1, p] / ctx1[t1]
                    if tri_g > tri_p and bi_g <= bi_p:
                        add(
                            "5 first-order limit",
                            f"P({g}|{t2},{t1})={tri_g:.3f} > P({p}|{t2},{t1})={tri_p:.3f}, "
                            f"but P({g}|{t1})={bi_g:.3f} <= P({p}|{t1})={bi_p:.3f}",
                        )

            # 6. tokenization: multi-word token kept whole (preprocessing fix 8)
            if " " in w:
                add("6 tokenization", f"multi-word token, {seen}x in training")

            # 7. smoothing: the tag would have been right with another alpha
            right_with = [a for a, ap in alt.items() if ap[i] == g]
            if right_with:
                add(
                    "7 smoothing",
                    f"correct with alpha={right_with}, wrong with alpha={hmm.alpha}",
                )

    # ── GPAC errors (only if the manual evaluation exists) ───────────────
    gpac_file = config.OUTPUTS_DIR / "predictions_gpac_manual.tsv"
    gpac_errors = 0
    if gpac_file.exists():
        # First five columns: sent_id, word, gold, hmm (baseline), unknown flag.
        rows = [
            l.rstrip("\n").split("\t")[:5] for l in open(gpac_file, encoding="utf-8")
        ][1:]
        by_sent = defaultdict(list)
        for sid, w, g, p, u in rows:
            by_sent[sid].append((w, g, p, u == "1"))
        for sid, toks in by_sent.items():
            words = [t[0] for t in toks]
            for i, (w, g, p, unk) in enumerate(toks):
                if g == p:
                    continue
                gpac_errors += 1
                base = {
                    "source": "GPAC",
                    "sent": sid,
                    "pos": i,
                    "word": w,
                    "gold": g,
                    "pred": p,
                    "sentence": mark(words, i),
                    "length": len(words),
                }
                seen = sum(word_tags[w].values())
                ev = (
                    "unknown to the model (not in WIC training vocabulary)"
                    if unk
                    else f"known word, training tags: {dict(word_tags[w].most_common(3))}"
                )
                counts["3 domain shift (GPAC)"] += 1
                examples["3 domain shift (GPAC)"].append(
                    {**base, "cause": "3 domain shift (GPAC)", "evidence": ev}
                )
                if w in ("አ", "ም", "የ") or len(w) == 1:
                    counts["6 tokenization"] += 1
                    examples["6 tokenization"].append(
                        {
                            **base,
                            "cause": "6 tokenization",
                            "evidence": "piece of a word split by GPAC cleaning / stray space",
                        }
                    )

    # ── Write ────────────────────────────────────────────────────────────
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    causes = [
        "1 ambiguous word",
        "2 unknown word",
        "3 domain shift (GPAC)",
        "4 rare tag",
        "5 first-order limit",
        "6 tokenization",
        "7 smoothing",
    ]
    with open(config.TABLES_DIR / "error_cause_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cause", "errors_flagged", "share_of_wic_test_errors"])
        for c in causes:
            share = "" if c.startswith("3") else round(counts[c] / n_errors, 4)
            w.writerow([c, counts[c], share])

    fields = [
        "cause",
        "source",
        "sent",
        "pos",
        "word",
        "gold",
        "pred",
        "evidence",
        "sentence",
    ]
    with open(
        config.TABLES_DIR / "error_examples.csv", "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for c in causes:
            # Shortest sentences first: easiest to show and explain.
            for ex in sorted(examples[c], key=lambda e: e["length"])[:MAX_EXAMPLES]:
                w.writerow(ex)

    # ── Console summary ──────────────────────────────────────────────────
    print(
        f"WIC test errors: {n_errors}"
        + (
            f"   GPAC manual-sample errors: {gpac_errors}"
            if gpac_file.exists()
            else "   (GPAC: run 'python -m src.gpac evaluate' first to include it)"
        )
    )
    print("\nErrors showing each cause (one error can show several):")
    for c in causes:
        if c.startswith("3"):
            print(
                f"  {c:24} {counts[c]:>5}"
                + ("" if gpac_file.exists() else "   (needs GPAC gold)")
            )
        else:
            print(
                f"  {c:24} {counts[c]:>5}  ({100 * counts[c] / n_errors:5.1f}% of WIC test errors)"
            )
    print(f"\nSmoothing: outcome changes when alpha changes from {hmm.alpha} to:")
    for a in ALPHAS_COMPARED:
        good = alpha_flips[(a, "chosen right, other wrong")]
        bad = alpha_flips[(a, "chosen wrong, other right")]
        print(
            f"  alpha={a}: {good} tokens fixed by alpha={hmm.alpha}, {bad} tokens broken (net {good - bad:+d})"
        )

    print("\nShortest example per cause:")
    for c in causes:
        if examples[c]:
            ex = min(examples[c], key=lambda e: e["length"])
            print(f"\n  [{c}]  {ex['word']}: gold {ex['gold']}, predicted {ex['pred']}")
            print(f"     {ex['sentence']}")
            print(f"     evidence: {ex['evidence']}")


if __name__ == "__main__":
    main()
