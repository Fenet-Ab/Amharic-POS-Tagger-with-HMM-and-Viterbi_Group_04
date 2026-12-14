import argparse
import json
from collections import Counter

import numpy as np

from src import config
from src.preprocess import load_split
from src.unknown_words import UNK, unk_class


class HMM:
    """
    A first-order HMM tagger's parameters.

    Usage:
        hmm = HMM.fit(train_sentences, k=1)   # count once
        hmm.smooth(alpha=0.1)                 # turn counts into log-probabilities
        hmm.smooth(alpha=0.01)                # cheap: no recounting needed
    """

    def __init__(
        self,
        tags,
        vocab,
        pi_counts,
        A_counts,
        B_counts,
        k,
        unk_mode="single",
        unk_classes=None,
    ):
        self.tags = list(tags)  # index -> tag
        self.vocab = list(vocab)  # index -> known word
        self.tag_index = {t: i for i, t in enumerate(self.tags)}
        self.word_index = {w: i for i, w in enumerate(self.vocab)}
        self.k = k

        # Unknown-word columns follow the |V| word columns. The baseline
        # ("single") has exactly one: <UNK>, the (|V|+1)-th column. The
        # extension (src/unknown_words.py) adds affix classes after it.
        self.unk_mode = unk_mode
        self.unk_classes = list(unk_classes) if unk_classes else [UNK]
        self.class_index = {
            c: len(self.vocab) + i for i, c in enumerate(self.unk_classes)
        }
        self.unk_index = self.class_index[UNK]  # generic fallback column

        # Raw counts, kept so that smoothing can be redone for any alpha.
        self.pi_counts = pi_counts  # shape (|T|,)
        self.A_counts = A_counts  # shape (|T|, |T|)
        self.B_counts = B_counts  # shape (|T|, |V|+1)

        self.alpha = None
        self.log_pi = self.log_A = self.log_B = None

    # ── Counting ──────────────────────────────────────────────────────────

    @classmethod
    def fit(cls, sentences, k=1, unk_mode="single"):
        """
        Count pi, A and B over the training sentences.

        Words seen <= k times are replaced by <UNK> BEFORE counting, so that
        B[t, <UNK>] learns which tags tend to produce rare (unknown-like) words.
        With unk_mode other than "single", each rare word goes to its affix
        class instead (extension; see src/unknown_words.py).
        """
        word_freq = Counter(w for s in sentences for w, _ in s)
        vocab = sorted(w for w, c in word_freq.items() if c > k)
        tags = sorted({t for s in sentences for _, t in s})
        classes = [UNK]
        if unk_mode != "single":
            rare = {unk_class(w, unk_mode) for w, c in word_freq.items() if c <= k}
            classes += sorted(rare - {UNK})

        hmm = cls(
            tags,
            vocab,
            np.zeros(len(tags)),
            np.zeros((len(tags), len(tags))),
            np.zeros((len(tags), len(vocab) + len(classes))),
            k,
            unk_mode,
            classes,
        )

        for sent in sentences:
            tag_ids = [hmm.tag_index[t] for _, t in sent]
            word_ids = [hmm.word_id(w) for w, _ in sent]

            # A. Initial: the first tag of each sentence.
            hmm.pi_counts[tag_ids[0]] += 1

            # B. Transitions: consecutive pairs INSIDE this sentence only.
            #    The last tag gets no successor, so it never enters the
            #    denominator C(t', .) -- exactly as the spec defines it.
            for prev, curr in zip(tag_ids, tag_ids[1:]):
                hmm.A_counts[prev, curr] += 1

            # C. Emissions: every (tag, word) pair.
            for t, w in zip(tag_ids, word_ids):
                hmm.B_counts[t, w] += 1

        return hmm

    def word_id(self, word):
        """Column of B for a word; a word outside V maps to its <UNK> class."""
        idx = self.word_index.get(word)
        if idx is not None:
            return idx
        if self.unk_mode == "single":
            return self.unk_index
        # A class never seen in training falls back to the generic <UNK>.
        return self.class_index.get(unk_class(word, self.unk_mode), self.unk_index)

    def is_unknown(self, word):
        return word not in self.word_index

    # ── Smoothing ─────────────────────────────────────────────────────────

    def smooth(self, alpha):
        """
        Add-alpha smoothing, stored as natural-log probabilities.

            pi(t)    = (C(start=t) + a) / (C(sentences) + a|T|)
            A(t'->t) = (C(t',t)    + a) / (C(t',.)      + a|T|)
            B(t,w)   = (C(t,w)     + a) / (C(t)         + a(|V|+C))

        C = number of unknown-word classes (1 in the baseline: |V|+1).

        Every row then sums to exactly 1 and nothing is 0, so log() never
        gives -inf and no Viterbi path is blocked.
        """
        T = len(self.tags)
        n_cols = self.B_counts.shape[1]  # |V| + C

        pi = (self.pi_counts + alpha) / (self.pi_counts.sum() + alpha * T)
        A = (self.A_counts + alpha) / (
            self.A_counts.sum(axis=1, keepdims=True) + alpha * T
        )
        B = (self.B_counts + alpha) / (
            self.B_counts.sum(axis=1, keepdims=True) + alpha * n_cols
        )

        self.alpha = alpha
        self.log_pi, self.log_A, self.log_B = np.log(pi), np.log(A), np.log(B)
        return self

    # ── Saving and loading (Task 4 loads without retraining) ──────────────

    def save(self, directory=config.MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "params.npz",
            log_pi=self.log_pi,
            log_A=self.log_A,
            log_B=self.log_B,
        )
        with open(directory / "vocab.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "tags": self.tags,
                    "vocab": self.vocab,
                    "unk_mode": self.unk_mode,
                    "unk_classes": self.unk_classes,
                },
                f,
                ensure_ascii=False,
            )
        with open(directory / "settings.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "alpha": self.alpha,
                    "k": self.k,
                    "unk_mode": self.unk_mode,
                    "normalize": config.NORMALIZE,
                    "seed": config.SEED,
                },
                f,
                indent=2,
            )

        # Human-readable copies required by the spec.
        import pandas as pd

        pd.Series(np.exp(self.log_pi), index=self.tags, name="pi").to_csv(
            directory / "pi.csv", header=True
        )
        pd.DataFrame(np.exp(self.log_A), index=self.tags, columns=self.tags).to_csv(
            directory / "A.csv"
        )

    @classmethod
    def load(cls, directory=config.MODELS_DIR):
        with open(directory / "vocab.json", encoding="utf-8") as f:
            v = json.load(f)
        with open(directory / "settings.json", encoding="utf-8") as f:
            s = json.load(f)
        p = np.load(directory / "params.npz")
        hmm = cls(
            v["tags"],
            v["vocab"],
            None,
            None,
            None,
            s["k"],
            v.get("unk_mode", "single"),
            v.get("unk_classes"),
        )
        hmm.alpha = s["alpha"]
        hmm.log_pi, hmm.log_A, hmm.log_B = p["log_pi"], p["log_A"], p["log_B"]
        return hmm


# ── Report outputs (Task 2 deliverables) ──────────────────────────────────


def write_report(hmm, train):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # pi table, sorted, with the raw count next to the smoothed probability.
    pd.DataFrame(
        {
            "tag": hmm.tags,
            "sentences_starting_with_tag": hmm.pi_counts.astype(int),
            "pi_smoothed": np.exp(hmm.log_pi),
        }
    ).sort_values("pi_smoothed", ascending=False).to_csv(
        config.TABLES_DIR / "pi.csv", index=False, float_format="%.6f"
    )

    # A matrix as CSV and heatmap.
    A = pd.DataFrame(np.exp(hmm.log_A), index=hmm.tags, columns=hmm.tags)
    A.to_csv(config.TABLES_DIR / "A_matrix.csv", float_format="%.6f")
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        A,
        cmap="viridis",
        square=True,
        cbar_kws={"label": "P(next tag | previous tag)"},
        xticklabels=True,
        yticklabels=True,
        ax=ax,
    )
    ax.set_xlabel("next tag  t")
    ax.set_ylabel("previous tag  t'")
    ax.set_title(f"Transition matrix A (add-alpha, alpha={hmm.alpha})")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "A_heatmap.png", dpi=150)
    plt.close(fig)

    # Top words per tag from B (the full B is in models/params.npz).
    B = np.exp(hmm.log_B)
    columns = hmm.vocab + hmm.unk_classes
    rows = []
    for i, tag in enumerate(hmm.tags):
        for rank, j in enumerate(np.argsort(-B[i])[:10], start=1):
            rows.append(
                {
                    "tag": tag,
                    "rank": rank,
                    "word": columns[j],
                    "count": int(hmm.B_counts[i, j]),
                    "P(word|tag)": B[i, j],
                }
            )
    pd.DataFrame(rows).to_csv(
        config.TABLES_DIR / "B_top_words.csv", index=False, float_format="%.6f"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Estimate HMM parameters on the training set."
    )
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--k", type=int)
    args = parser.parse_args()

    # Settings: command line > chosen by tune.py > a placeholder default.
    chosen = config.MODELS_DIR / "chosen_settings.json"
    defaults = (
        json.loads(chosen.read_text()) if chosen.exists() else {"alpha": 0.1, "k": 1}
    )
    alpha = args.alpha if args.alpha is not None else defaults["alpha"]
    k = args.k if args.k is not None else defaults["k"]

    train = load_split(config.TRAIN_FILE)
    hmm = HMM.fit(train, k=k).smooth(alpha)
    hmm.save()
    write_report(hmm, train)

    unk_tokens = int(hmm.B_counts[:, len(hmm.vocab) :].sum())
    n_tokens = int(hmm.B_counts.sum())
    print(f"alpha={alpha}  k={k}")
    print(
        f"|T| = {len(hmm.tags)} tags,  |V| = {len(hmm.vocab)} known words (+1 <UNK> column)"
    )
    print(
        f"training tokens mapped to <UNK>: {unk_tokens} / {n_tokens} ({100 * unk_tokens / n_tokens:.1f}%)"
    )
    print(
        f"sentences: {int(hmm.pi_counts.sum())}   counted transitions: {int(hmm.A_counts.sum())}"
    )


if __name__ == "__main__":
    main()
