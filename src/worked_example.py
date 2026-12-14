import csv

import numpy as np

from src import config
from src.hmm import HMM
from src.preprocess import load_split
from src.viterbi import viterbi

# The worked-example sentence (training sentence, chosen for its ambiguity):
# "The company will produce 10 thousand tons of fertilizer this year."
WORDS = ["ኩባንያው", "ዘንድሮ", "10 ሺ ቶን", "ማዳበሪያ", "ያመርታል", "።"]
GOLD = ["N", "ADV", "NUMCR", "N", "V", "PUNC"]
TOP = 5


def fmt(x):
    return f"{x:8.3f}"


def trace(hmm):
    tags, score, delta, psi = viterbi(WORDS, hmm, return_tables=True)
    T = hmm.tags
    obs = [hmm.word_id(w) for w in WORDS]

    print("=" * 78)
    print("WORKED EXAMPLE:", " ".join(WORDS))
    print(f"model: alpha={hmm.alpha}, k={hmm.k}")
    print("=" * 78)

    full_rows, top_rows = [], []
    for i, w in enumerate(WORDS):
        unk = "  (unknown -> <UNK>)" if hmm.is_unknown(w) else ""
        print(f"\nPosition {i}: {w}{unk}")
        print(f"  {'tag':7}{'log B':>9}{'best prev':>11}{'log A':>9}{'delta':>10}")
        order = np.argsort(-delta[i])
        for rank, t in enumerate(order):
            logB = hmm.log_B[t, obs[i]]
            if i == 0:
                prev, logA = "START", hmm.log_pi[t]  # log pi plays the role of A
            else:
                p = psi[i, t]
                prev, logA = T[p], hmm.log_A[p, t]
            row = {
                "position": i,
                "word": w,
                "tag": T[t],
                "log_B": round(logB, 4),
                "best_prev": prev,
                "log_A_or_pi": round(logA, 4),
                "delta": round(delta[i, t], 4),
                "rank": rank + 1,
            }
            full_rows.append(row)
            if rank < TOP:
                top_rows.append(row)
                mark = " <- on best path" if T[t] == tags[i] else ""
                print(
                    f"  {T[t]:7}{fmt(logB)}{prev:>11}{fmt(logA)}{fmt(delta[i, t]):>10}{mark}"
                )

    # Termination + backtracking, spelled out.
    print("\nTermination: best final cell =", tags[-1], f"with delta = {score:.3f}")
    print("Backtracking (follow psi from the end):")
    print("  " + "  <-  ".join(reversed(tags)))

    # What did the transitions contribute? Compare with emission-only tagging.
    emission_only = [T[int(hmm.log_B[:, o].argmax())] for o in obs]
    print("\nViterbi vs emission-only (best tag for each word in isolation):")
    print(f"  {'word':12}{'gold':8}{'emission-only':15}{'viterbi':9}")
    for w, g, e, v in zip(WORDS, GOLD, emission_only, tags):
        note = "  <- context changed the decision" if e != v else ""
        print(f"  {w:12}{g:8}{e:15}{v:9}{note}")

    for name, rows in (
        ("viterbi_trace_full.csv", full_rows),
        ("viterbi_trace_top5.csv", top_rows),
    ):
        with open(config.TABLES_DIR / name, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    return tags, delta, psi


def hand_calculation(hmm, delta):
    """Write out the recursion at position 1 (ዘንድሮ) term by term."""
    T, ti = hmm.tags, hmm.tag_index
    o1 = hmm.word_id(WORDS[1])
    print("\n" + "=" * 78)
    print(f"BY HAND: delta[1, t] for the word {WORDS[1]}")
    print("delta[1,t] = max over t' ( delta[0,t'] + log A(t'->t) ) + log B(t, word)")
    print("=" * 78)
    candidates = ["ADV", "N", "NP"]
    prevs = [T[p] for p in np.argsort(-delta[0])[:3]]
    for t in candidates:
        print(f"\n t = {t}:   log B({t}, {WORDS[1]}) = {hmm.log_B[ti[t], o1]:.3f}")
        best = None
        for p in prevs:
            v = delta[0, ti[p]] + hmm.log_A[ti[p], ti[t]]
            print(
                f"   from {p:5}: {delta[0, ti[p]]:8.3f} + ({hmm.log_A[ti[p], ti[t]]:7.3f}) = {v:8.3f}"
            )
            best = max(best or (-np.inf, None), (v, p))
        total = best[0] + hmm.log_B[ti[t], o1]
        print(
            f"   best predecessor {best[1]} -> delta = {best[0]:.3f} + ({hmm.log_B[ti[t], o1]:.3f}) = {total:.3f}"
        )


def underflow_demo(hmm):
    """Multiply raw probabilities along the best path of the longest sentence."""
    sents = (
        load_split(config.TRAIN_FILE)
        + load_split(config.VAL_FILE)
        + load_split(config.TEST_FILE)
    )
    sent = max(sents, key=len)
    words = [w for w, _ in sent]
    tags = viterbi(words, hmm)
    idx = [hmm.tag_index[t] for t in tags]
    obs = [hmm.word_id(w) for w in words]

    product, log_sum, rows, first_zero = 1.0, 0.0, [], None
    for i in range(len(words)):
        lp = (
            hmm.log_pi[idx[0]] if i == 0 else hmm.log_A[idx[i - 1], idx[i]]
        ) + hmm.log_B[idx[i], obs[i]]
        product *= float(np.exp(lp))
        log_sum += lp
        rows.append(
            {"token": i + 1, "raw_product": product, "log_score": round(log_sum, 3)}
        )
        if product == 0.0 and first_zero is None:
            first_zero = i + 1

    print("\n" + "=" * 78)
    print(f"UNDERFLOW: best path of the longest sentence ({len(words)} tokens)")
    print("=" * 78)
    show = sorted({1, 10, 25, 50, 75, 100, first_zero or len(words), len(words)})
    print(f"  {'tokens':>7}{'raw product (float64)':>26}{'log score':>14}")
    for r in rows:
        if r["token"] in show:
            print(f"  {r['token']:>7}{r['raw_product']:>26.3e}{r['log_score']:>14.3f}")
    if first_zero:
        print(
            f"\n  The raw product becomes exactly 0.0 at token {first_zero}: smaller than the"
        )
        print("  smallest positive float64 (~4.9e-324). Every path would then score 0,")
        print("  so max/argmax could no longer tell paths apart.")
        print(f"  The log score stays an ordinary number: {log_sum:.1f}.")

    with open(config.TABLES_DIR / "underflow_demo.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["token", "raw_product", "log_score"])
        wr.writeheader()
        wr.writerows(rows)


def trellis_figure(hmm, tags, delta, psi, positions=(3, 4, 5), per_col=4):
    """Trellis for selected positions; 3-5 is where context decides (V at ያመርታል)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # Amharic letters need an Ethiopic font; Latin text falls back to DejaVu.
    if config.ETHIOPIC_FONT.exists():
        font_manager.fontManager.addfont(str(config.ETHIOPIC_FONT))
        plt.rcParams["font.family"] = ["Noto Sans Ethiopic", "DejaVu Sans"]

    fig, ax = plt.subplots(figsize=(11, 6))
    coords = {}
    col = {i: c for c, i in enumerate(positions)}
    for i in positions:
        top = list(np.argsort(-delta[i])[:per_col])
        on_path = hmm.tag_index[tags[i]]
        if on_path not in top:
            top[-1] = on_path
        for r, t in enumerate(top):
            coords[(i, t)] = (col[i] * 3.5, -r * 1.3)
    for (i, t), (x, y) in coords.items():
        if i > 0:
            p = psi[i, t]
            if (i - 1, p) in coords:
                px, py = coords[(i - 1, p)]
                best = tags[i] == hmm.tags[t] and tags[i - 1] == hmm.tags[p]
                ax.annotate(
                    "",
                    xy=(x - 0.75, y),
                    xytext=(px + 0.75, py),
                    arrowprops=dict(
                        arrowstyle="->",
                        lw=2.5 if best else 1,
                        color="#c0392b" if best else "#999999",
                    ),
                )
        best_node = tags[i] == hmm.tags[t]
        ax.text(
            x,
            y,
            f"{hmm.tags[t]}\nδ={delta[i, t]:.2f}",
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(
                boxstyle="round",
                fc="#fde2e0" if best_node else "white",
                ec="#c0392b" if best_node else "#555555",
                lw=2 if best_node else 1,
            ),
        )
    for i in positions:
        ax.text(
            col[i] * 3.5, 1.1, f"position {i}\n{WORDS[i]}", ha="center", fontsize=11
        )
    ax.set_xlim(-1.2, (len(positions) - 1) * 3.5 + 1.2)
    ax.set_ylim(-per_col * 1.3, 1.9)
    ax.axis("off")
    ax.set_title(
        "Viterbi trellis: top tags per position, arrows = backpointers ψ, red = best path"
    )
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "viterbi_trellis.png", dpi=150)
    plt.close(fig)


def main():
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    hmm = HMM.load()
    tags, delta, psi = trace(hmm)
    hand_calculation(hmm, delta)
    underflow_demo(hmm)
    trellis_figure(hmm, tags, delta, psi)


if __name__ == "__main__":
    main()
