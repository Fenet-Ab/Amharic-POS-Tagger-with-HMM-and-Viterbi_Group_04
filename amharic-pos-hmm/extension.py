import csv
import time

import numpy as np

from src import config
from src.baseline import MostFrequentTag
from src.evaluate import mcnemar, scores
from src.hmm import HMM
from src.preprocess import load_split
from src.tune import evaluate_on
from src.viterbi import viterbi


def tag_all(sentences, tagger):
    gold, pred, words = [], [], []
    for s in sentences:
        w = [x for x, _ in s]
        gold += [t for _, t in s]
        pred += tagger(w)
        words += w
    return gold, pred, words


def main():
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    train = load_split(config.TRAIN_FILE)
    val = load_split(config.VAL_FILE)

    # ── 1. Validation grid ───────────────────────────────────────────────
    rows = []
    print(
        f"{'mode':15}{'k':>2}{'alpha':>8}{'classes':>9}{'val acc':>9}{'known':>8}{'unknown':>9}"
    )
    t0 = time.time()
    for mode in config.UNK_MODE_CANDIDATES:
        for k in config.K_CANDIDATES:
            hmm = HMM.fit(train, k=k, unk_mode=mode)
            for alpha in config.ALPHA_CANDIDATES:
                hmm.smooth(alpha)
                r = {
                    "unk_mode": mode,
                    "k": k,
                    "alpha": alpha,
                    "n_unk_classes": len(hmm.unk_classes),
                    **evaluate_on(val, hmm),
                }
                rows.append(r)
                print(
                    f"{mode:15}{k:>2}{alpha:>8}{r['n_unk_classes']:>9}{100 * r['accuracy']:>8.2f}%"
                    f"{100 * r['known_accuracy']:>7.2f}%{100 * r['unknown_accuracy']:>8.2f}%"
                )
    print(f"({time.time() - t0:.0f}s)")

    with open(config.TABLES_DIR / "extension_tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(
                {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
            )

    best = max(rows, key=lambda r: r["accuracy"])
    best_single = max(
        (r for r in rows if r["unk_mode"] == "single"), key=lambda r: r["accuracy"]
    )
    print(
        f"\nChosen on validation: mode={best['unk_mode']}, alpha={best['alpha']}, k={best['k']} "
        f"({100 * best['accuracy']:.2f}% vs {100 * best_single['accuracy']:.2f}% for the single-<UNK> model)"
    )

    # ── 2. Train the chosen extended model ───────────────────────────────
    ext = HMM.fit(train, k=best["k"], unk_mode=best["unk_mode"]).smooth(best["alpha"])
    ext.save(config.MODELS_EXT_DIR)

    # Learned classes: how often each was seen in training, and its top tags.
    with open(
        config.TABLES_DIR / "extension_unknown_classes.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow(["class", "training_tokens", "top_tags"])
        V = len(ext.vocab)
        for c in ext.unk_classes:
            col = ext.B_counts[:, ext.class_index[c]]
            top = np.argsort(-col)[:3]
            w.writerow(
                [
                    c,
                    int(col.sum()),
                    ", ".join(
                        f"{ext.tags[i]} {int(col[i])}" for i in top if col[i] > 0
                    ),
                ]
            )

    # ── 3. Test set, once ────────────────────────────────────────────────
    test = load_split(config.TEST_FILE)
    base_hmm = HMM.load(config.MODELS_DIR)
    mft = MostFrequentTag().fit(train)

    gold, p_ext, words = tag_all(test, lambda w: viterbi(w, ext))
    _, p_hmm, _ = tag_all(test, lambda w: viterbi(w, base_hmm))
    _, p_mft, _ = tag_all(test, mft.tag)
    labels = sorted(set(gold) | set(p_ext) | set(p_hmm) | set(p_mft))
    unknown = np.array(
        [base_hmm.is_unknown(w) for w in words]
    )  # same vocabulary at k=1
    g = np.array(gold)

    results = []
    for name, pred in (
        ("Most-frequent-tag baseline", p_mft),
        (f"HMM, single <UNK> (alpha={base_hmm.alpha}, k={base_hmm.k})", p_hmm),
        (
            f"HMM + affix classes ({best['unk_mode']}, alpha={best['alpha']}, k={best['k']})",
            p_ext,
        ),
    ):
        p = np.array(pred)
        results.append(
            {
                "model": name,
                **scores(gold, pred, labels),
                "known_word_accuracy": float(np.mean(p[~unknown] == g[~unknown])),
                "unknown_word_accuracy": float(np.mean(p[unknown] == g[unknown])),
            }
        )
    with open(config.TABLES_DIR / "extension_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        for r in results:
            w.writerow(
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            )

    tests = [
        ("extended HMM vs single-<UNK> HMM", p_hmm, p_ext),
        ("extended HMM vs most-frequent-tag baseline", p_mft, p_ext),
    ]
    with open(config.TABLES_DIR / "extension_significance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "comparison",
                "first_wrong_second_right",
                "first_right_second_wrong",
                "chi2",
                "p_value",
            ]
        )
        sig = []
        for name, a, b in tests:
            n01, n10, chi2, p = mcnemar(gold, a, b)
            w.writerow([name, n01, n10, round(chi2, 2), f"{p:.3g}"])
            sig.append((name, n01, n10, chi2, p))

    print(
        f"\nTEST SET ({len(gold)} tokens, {100 * unknown.mean():.2f}% unknown), run once:"
    )
    print(f"{'':58}{'acc':>8}{'known':>8}{'unknown':>9}{'macroF1':>9}")
    for r in results:
        print(
            f"{r['model']:58}{100 * r['accuracy']:>7.2f}%{100 * r['known_word_accuracy']:>7.2f}%"
            f"{100 * r['unknown_word_accuracy']:>8.2f}%{100 * r['macro_f1']:>8.2f}%"
        )
    print()
    for name, n01, n10, chi2, p in sig:
        print(f"McNemar, {name}: {n01} fixed, {n10} broken, chi2={chi2:.1f}, p={p:.3g}")


if __name__ == "__main__":
    main()
