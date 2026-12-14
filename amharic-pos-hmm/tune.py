import csv
import json
import time

from src import config
from src.hmm import HMM, write_report
from src.preprocess import load_split
from src.viterbi import viterbi


def evaluate_on(sentences, hmm):
    """Token accuracy overall, on known words and on unknown words."""
    correct = total = k_correct = k_total = u_correct = u_total = 0
    for sent in sentences:
        words = [w for w, _ in sent]
        pred = viterbi(words, hmm)
        for (w, gold), p in zip(sent, pred):
            hit = gold == p
            correct += hit
            total += 1
            if hmm.is_unknown(w):
                u_correct += hit
                u_total += 1
            else:
                k_correct += hit
                k_total += 1
    return {
        "accuracy": correct / total,
        "known_accuracy": k_correct / k_total,
        "unknown_accuracy": u_correct / u_total if u_total else float("nan"),
        "unknown_rate": u_total / total,
    }


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k in config.K_CANDIDATES:
        r = [x for x in rows if x["k"] == k]
        ax.plot(
            [x["alpha"] for x in r],
            [100 * x["accuracy"] for x in r],
            marker="o",
            label=f"k = {k}",
        )
    ax.set_xscale("log")
    ax.set_xlabel("alpha (log scale)")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("Smoothing / <UNK> threshold tuning on the validation set")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "tuning.png", dpi=150)
    plt.close(fig)


def main():
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train = load_split(config.TRAIN_FILE)
    val = load_split(config.VAL_FILE)

    rows = []
    print(
        f"{'k':>2} {'alpha':>8} {'val acc':>8} {'known':>8} {'unknown':>8} {'OOV rate':>9}"
    )
    t0 = time.time()
    for k in config.K_CANDIDATES:
        hmm = HMM.fit(train, k=k)  # count once per k
        for alpha in config.ALPHA_CANDIDATES:
            hmm.smooth(alpha)  # re-smooth only
            r = {"k": k, "alpha": alpha, **evaluate_on(val, hmm)}
            rows.append(r)
            print(
                f"{k:>2} {alpha:>8} {100 * r['accuracy']:>7.2f}% {100 * r['known_accuracy']:>7.2f}% "
                f"{100 * r['unknown_accuracy']:>7.2f}% {100 * r['unknown_rate']:>8.2f}%"
            )
    print(f"({time.time() - t0:.1f}s)")

    with open(config.TABLES_DIR / "tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    key: (round(v, 6) if isinstance(v, float) else v)
                    for key, v in r.items()
                }
            )
    plot(rows)

    best = max(rows, key=lambda r: r["accuracy"])
    chosen = {
        "alpha": best["alpha"],
        "k": best["k"],
        "validation_accuracy": round(best["accuracy"], 6),
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (config.MODELS_DIR / "chosen_settings.json").write_text(
        json.dumps(chosen, indent=2)
    )
    print(
        f"\nChosen on validation: alpha={best['alpha']}, k={best['k']} "
        f"({100 * best['accuracy']:.2f}%)"
    )

    # Final model: trained on the training set only, with the chosen settings.
    final = HMM.fit(train, k=best["k"]).smooth(best["alpha"])
    final.save()
    write_report(final, train)
    print("Final model saved to models/ and pi / A / B tables regenerated.")


if __name__ == "__main__":
    main()
