import csv
import gzip
import random
import re
from collections import Counter, defaultdict

from src import config
from src.tokenizer import normalize_word

# ── Patterns ──────────────────────────────────────────────────────────────

DOC_OPEN = re.compile(r'^<doc id="([^"]+)"')
# Amharic letters (fidel), excluding the Ethiopic punctuation block ፠-፨.
ETHIOPIC_LETTER = re.compile(r"[ሀ-፟፩-፿]")
# Bad encodings of a quote mark: the Unicode replacement character
# (from invalid UTF-8 bytes) and the C1 control characters U+0093/U+0094
# (Windows-1252 “ ” saved with the wrong encoding).
BROKEN_QUOTE = {"�", "\u0093", "\u0094"}
# Punctuation that WIC sometimes leaves stuck to a word.
TRAILING_PUNCT = ("።", "፣", "፤", '"', "/")
LEADING_PUNCT = ('"', "/")


# ── Token-level cleaning ──────────────────────────────────────────────────


def split_glued(word: str, tag: str):
    """
    Peel punctuation off the edges of a word and give it its own PUNC token.

    The word keeps its original tag. Inner punctuation (ፍ/ቤት, ስነ-ስርአት)
    is left alone, exactly as tokenize_raw() does with raw text.

    >>> split_glued('አረጋግጠዋል።', 'V')
    [('አረጋግጠዋል', 'V'), ('።', 'PUNC')]
    >>> split_glued('"ጉሳኦ"', 'VREL')
    [('"', 'PUNC'), ('ጉሳኦ', 'VREL'), ('"', 'PUNC')]
    >>> split_glued('ፍ/ቤት', 'N')
    [('ፍ/ቤት', 'N')]
    """
    before, after = [], []
    while len(word) > 1 and word.startswith(LEADING_PUNCT):
        before.append((word[0], "PUNC"))
        word = word[1:].lstrip()
    while len(word) > 1 and word.endswith(TRAILING_PUNCT):
        after.insert(0, (word[-1], "PUNC"))
        word = word[:-1].rstrip()
    return before + [(word, tag)] + after


def clean_token(fields: list[str], log: Counter):
    """
    Apply the token-level fixes to one corpus line.

    Returns (tokens, broken):
      tokens  list of (word, tag) pairs, possibly empty (line dropped)
      broken  True if this token makes its whole sentence unusable
    """
    # Fix 2 / 3: lines with two columns instead of three.
    if len(fields) == 2:
        word, second = fields
        if word == "።":  # tag column missing
            log["fix 3: missing tag on '።' set to PUNC"] += 1
            fields = [word, "PUNC"]
        elif word == second:  # page counter like "1\t1"
            log["fix 2: junk page-counter line dropped"] += 1
            return [], False
        else:
            log["other malformed line dropped"] += 1
            return [], False
    elif len(fields) != 3:
        log["other malformed line dropped"] += 1
        return [], False

    word, tag = fields[0], fields[1].strip()

    # Encoding repair: a broken quote character becomes a plain ".
    if word.strip() in BROKEN_QUOTE:
        log["encoding: broken quote character repaired to '\"'"] += 1
        word = '"'

    # Fix 5: blank or invisible tokens.
    if not word.strip():
        log["fix 5: blank token dropped"] += 1
        return [], False

    # Fix 4: the full stop with a wrong tag.
    if word == "።" and tag != "PUNC":
        log[f"fix 4: '።' tagged {tag} re-tagged PUNC"] += 1
        tag = "PUNC"

    # Fix 6: a 'PUNC' token that contains Amharic letters is a word or a
    # whole sentence stored as one token. Its real tags are lost, so the
    # sentence it sits in is unusable.
    if tag == "PUNC" and ETHIOPIC_LETTER.search(word):
        log["fix 6: PUNC token containing Amharic letters (sentence dropped)"] += 1
        return [(word, tag)], True

    # Fix 7: punctuation stuck to the edge of a word.
    if tag != "PUNC":
        pieces = split_glued(word, tag)
        if len(pieces) > 1:
            log["fix 7: punctuation split off a word"] += 1
    else:
        pieces = [(word, tag)]

    # Fix 8 (multi-word tokens are kept whole) + spelling normalization.
    out = []
    for w, t in pieces:
        nw = normalize_word(w)
        if " " in nw:
            log["fix 8: multi-word token kept as one token"] += 1
        if nw != _SPACES.sub(" ", w).strip():
            log["normalization: token spelling changed"] += 1
        out.append((nw, t))
    return out, False


_SPACES = re.compile(r"\s+")


# ── Corpus parsing ────────────────────────────────────────────────────────


def parse_wic(path, log: Counter):
    """
    Parse the vertical file into {doc_id: [sentence, ...]}, where each
    sentence is a list of (word, tag) pairs in the original order.
    """
    # Checks that may legitimately find nothing: register them so the log
    # reports an explicit 0 instead of silently omitting them.
    for key in (
        "fix 1: sentence closed by markup, not by ።",
        "orphan punctuation attached to previous sentence",
        "other malformed line dropped",
    ):
        log[key] += 0

    docs = defaultdict(list)
    doc_id = None
    sentence, broken = [], False

    def close_sentence(forced: bool):
        nonlocal sentence, broken
        if sentence:
            if broken:
                log["fix 6: sentences dropped"] += 1
                log["fix 6: tokens dropped with them"] += len(sentence)
            elif all(t == "PUNC" for _, t in sentence) and docs[doc_id]:
                # Orphan punctuation, e.g. the closing quote in
                # ...ብለዋል ። "  -> attach to the previous sentence.
                docs[doc_id][-1].extend(sentence)
                log["orphan punctuation attached to previous sentence"] += 1
            else:
                docs[doc_id].append(sentence)
                if forced and sentence[-1][0] not in config.SENTENCE_END_TOKENS:
                    log["fix 1: sentence closed by markup, not by ።"] += 1
        sentence, broken = [], False

    with gzip.open(path, "rb") as f:
        for raw in f:
            log["lines read"] += 1
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                log["encoding: line with invalid UTF-8 bytes"] += 1
                line = raw.decode("utf-8", errors="replace")
            line = line.rstrip("\n")

            if line.startswith("<"):
                m = DOC_OPEN.match(line)
                close_sentence(forced=True)
                if m:
                    doc_id = m.group(1)
                    log["articles"] += 1
                continue

            tokens, is_broken = clean_token(line.split("\t"), log)
            broken = broken or is_broken
            for word, tag in tokens:
                sentence.append((word, tag))
                if word in config.SENTENCE_END_TOKENS:
                    close_sentence(forced=False)

    close_sentence(forced=True)
    return docs


# ── Split, statistics, output ─────────────────────────────────────────────


def split_articles(doc_ids):
    """Shuffle article IDs with the fixed seed and cut 80 / 10 / 10."""
    ids = sorted(doc_ids)  # sort first: same input order every run
    random.Random(config.SEED).shuffle(ids)
    n = len(ids)
    n_train = int(n * config.TRAIN_SHARE)
    n_val = int(n * config.VAL_SHARE)
    return {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }


def subset_stats(name, sentences, n_docs):
    words = [w for s in sentences for w, _ in s]
    tags = {t for s in sentences for _, t in s}
    return {
        "subset": name,
        "articles": n_docs,
        "sentences": len(sentences),
        "tokens": len(words),
        "word_types": len(set(words)),
        "tags": len(tags),
        "mean_sentence_len": round(len(words) / len(sentences), 2),
    }


def write_split(path, sentences_with_docs, start_id):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(
            f,
            delimiter="\t",
            quoting=csv.QUOTE_NONE,
            escapechar=None,
            quotechar=None,
            lineterminator="\n",
        )
        w.writerow(["sent_id", "doc_id", "word", "tag"])
        sid = start_id
        for doc_id, sent in sentences_with_docs:
            for word, tag in sent:
                w.writerow([sid, doc_id, word, tag])
            sid += 1
    return sid


def main():
    for d in (config.PROCESSED_DIR, config.LOGS_DIR, config.TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    log = Counter()
    docs = parse_wic(config.RAW_WIC, log)
    split = split_articles(docs.keys())

    # Safety checks: the rules from spec 3.1 / 3.2.
    all_sets = [set(v) for v in split.values()]
    assert not (
        all_sets[0] & all_sets[1]
        or all_sets[0] & all_sets[2]
        or all_sets[1] & all_sets[2]
    ), "an article is in two subsets"
    for sents in docs.values():
        for s in sents:
            assert s, "empty sentence"
            assert all(w and t for w, t in s), "token without word or tag"

    # Write the three files; sentence IDs run on across subsets so every
    # sentence in the project has one unique ID.
    stats, tag_counts = [], {}
    paths = {
        "train": config.TRAIN_FILE,
        "val": config.VAL_FILE,
        "test": config.TEST_FILE,
    }
    next_id = 1
    everything = []
    for name in ("train", "val", "test"):
        pairs = [(d, s) for d in split[name] for s in docs[d]]
        next_id = write_split(paths[name], pairs, next_id)
        sents = [s for _, s in pairs]
        everything += sents
        stats.append(subset_stats(name, sents, len(split[name])))
        tag_counts[name] = Counter(t for s in sents for _, t in s)
    stats.append(subset_stats("overall", everything, len(docs)))
    tag_counts["overall"] = sum(tag_counts.values(), Counter())

    with open(
        config.TABLES_DIR / "corpus_stats.csv", "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)

    total = sum(tag_counts["overall"].values())
    with open(
        config.TABLES_DIR / "tag_inventory.csv", "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(["tag", "count", "share_pct", "train", "val", "test"])
        for tag, c in tag_counts["overall"].most_common():
            w.writerow(
                [
                    tag,
                    c,
                    round(100 * c / total, 2),
                    tag_counts["train"][tag],
                    tag_counts["val"][tag],
                    tag_counts["test"][tag],
                ]
            )

    with open(config.LOGS_DIR / "preprocessing_log.txt", "w", encoding="utf-8") as f:
        f.write(
            f"Preprocessing log for {config.RAW_WIC.name}  (seed={config.SEED}, "
            f"normalize={config.NORMALIZE})\n\n"
        )
        f.writelines(f"{log[key]:>8}  {key}\n" for key in sorted(log))

    # Console summary.
    print(open(config.LOGS_DIR / "preprocessing_log.txt", encoding="utf-8").read())
    print(
        f"{'subset':<8} {'articles':>8} {'sents':>7} {'tokens':>8} {'types':>7} {'tags':>5} {'avg len':>8}"
    )
    for r in stats:
        print(
            f"{r['subset']:<8} {r['articles']:>8} {r['sentences']:>7} {r['tokens']:>8} "
            f"{r['word_types']:>7} {r['tags']:>5} {r['mean_sentence_len']:>8}"
        )


# ── Loader used by every later step ───────────────────────────────────────


def load_split(path):
    """
    Read a processed file back into a list of sentences,
    each a list of (word, tag) pairs.
    """
    sentences, current, current_id = [], [], None
    with open(path, encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            sid, _doc, word, tag = line.rstrip("\n").split("\t")
            if sid != current_id and current:
                sentences.append(current)
                current = []
            current_id = sid
            current.append((word, tag))
    if current:
        sentences.append(current)
    return sentences


if __name__ == "__main__":
    main()
