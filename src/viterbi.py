import itertools

import numpy as np


def viterbi(words, hmm, return_tables=False):
    """
    Tag one sentence.

    words   list of tokens (already tokenized and normalized)
    hmm     an HMM with log_pi, log_A, log_B set (see src/hmm.py)

    Returns the list of predicted tags. With return_tables=True, returns
    (tags, best_log_score, delta, psi) so the trace can be inspected:
        delta[i, t]  best log-score of any path ending in tag t at position i
        psi[i, t]    previous tag (index) on that best path

    Ties are broken by taking the lowest tag index (numpy argmax).
    Complexity: O(n * |T|^2) time, O(n * |T|) memory.
    """
    n = len(words)
    if n == 0:
        return ([], 0.0, None, None) if return_tables else []

    T = len(hmm.tags)
    obs = [hmm.word_id(w) for w in words]  # unknown words -> <UNK> column

    delta = np.empty((n, T))
    psi = np.zeros((n, T), dtype=int)

    # ── 1. Initialization ────────────────────────────────────────────────
    # Start in tag t and emit the first word.
    delta[0] = hmm.log_pi + hmm.log_B[:, obs[0]]

    # ── 2. Recursion ─────────────────────────────────────────────────────
    for i in range(1, n):
        # scores[t', t] = best path to t' at i-1, then the step t' -> t.
        # Shape (T, T): rows = previous tag, columns = current tag.
        scores = delta[i - 1][:, None] + hmm.log_A
        psi[i] = scores.argmax(axis=0)  # best predecessor for each t
        delta[i] = scores.max(axis=0) + hmm.log_B[:, obs[i]]

    # ── 3. Termination ───────────────────────────────────────────────────
    last = int(delta[n - 1].argmax())
    best_score = float(delta[n - 1, last])

    # ── 4. Backtracking ──────────────────────────────────────────────────
    path = [last]
    for i in range(n - 1, 0, -1):
        path.append(int(psi[i, path[-1]]))
    path.reverse()

    tags = [hmm.tags[t] for t in path]
    if return_tables:
        return tags, best_score, delta, psi
    return tags


def path_log_score(words, tag_indices, hmm):
    """Log-score of one specific tag path (used by the brute-force check)."""
    obs = [hmm.word_id(w) for w in words]
    s = hmm.log_pi[tag_indices[0]] + hmm.log_B[tag_indices[0], obs[0]]
    for i in range(1, len(words)):
        s += (
            hmm.log_A[tag_indices[i - 1], tag_indices[i]]
            + hmm.log_B[tag_indices[i], obs[i]]
        )
    return s


def brute_force(words, hmm):
    """Score every one of |T|^n paths. Only feasible for tiny n."""
    T = range(len(hmm.tags))
    best = max(
        itertools.product(T, repeat=len(words)),
        key=lambda p: path_log_score(words, p, hmm),
    )
    return [hmm.tags[t] for t in best], path_log_score(words, best, hmm)


# ── Self-check ────────────────────────────────────────────────────────────


def main():
    import random
    import time

    from src import config
    from src.hmm import HMM
    from src.preprocess import load_split

    hmm = HMM.load()

    # 1. Correctness: Viterbi == brute force on real 3-token windows.
    #    Each window is scored as a standalone sequence; the point is to
    #    check the algorithm, so real word combinations are enough.
    val = load_split(config.VAL_FILE)
    rng = random.Random(config.SEED)
    windows = []
    for s in rng.sample(val, 20):
        start = rng.randrange(0, max(1, len(s) - 2))
        windows.append([w for w, _ in s[start : start + 3]])

    t0 = time.time()
    agree = 0
    for words in windows:
        v_tags, v_score, _, _ = viterbi(words, hmm, return_tables=True)
        b_tags, b_score = brute_force(words, hmm)
        same = np.isclose(v_score, b_score)
        agree += same
        if not same:
            print("MISMATCH", words, v_tags, b_tags, v_score, b_score)
    print(
        f"Viterbi vs brute force (31^3 = {31**3} paths each): "
        f"{agree}/{len(windows)} windows identical  [{time.time() - t0:.1f}s]"
    )

    # 2. Speed on the whole validation set.
    t0 = time.time()
    n_tokens = 0
    for s in val:
        viterbi([w for w, _ in s], hmm)
        n_tokens += len(s)
    dt = time.time() - t0
    print(
        f"Tagged {len(val)} validation sentences ({n_tokens} tokens) in {dt:.2f}s "
        f"= {n_tokens / dt:,.0f} tokens/s"
    )


if __name__ == "__main__":
    main()
