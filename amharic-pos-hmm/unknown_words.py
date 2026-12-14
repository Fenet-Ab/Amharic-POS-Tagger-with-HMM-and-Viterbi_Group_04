import json
import os
import re
from functools import lru_cache

from amharic_morph import morphology as _m

UNK = "<UNK>"
MODES = ("single", "prefix", "suffix", "prefix+suffix", "morph")

_DIGIT = re.compile(r"\d")

# Affix inventories from amharic-morph (segment_word's default tables).
_PREFIX_TABLE = _m.segment_word.__defaults__[2]
_SUFFIX_TABLE = _m.segment_word.__defaults__[3]
# Slot 0: prepositions (ስለ ወደ እንደ እስከ በየ የ በ ከ ለ). Slot 1: verb prefixes
# (ሚ ሲ ሊ ቢ እንዲ ሳይ ...). Longest first, so እንደ wins over እ.
PREPOSITIONS = sorted(
    {p.morpheme for p in _PREFIX_TABLE if p.slot == 0}, key=len, reverse=True
)
VERB_PREFIXES = sorted(
    {p.morpheme for p in _PREFIX_TABLE if p.slot == 1}, key=len, reverse=True
)
SUFFIX_TAILS = sorted({s.tail for s in _SUFFIX_TABLE if s.tail}, key=len, reverse=True)

MIN_STEM = 2  # never strip an affix if fewer than 2 characters would remain


def _prefix(word):
    """Preposition, then verb prefix: የሚከተሉት -> 'የ+ሚ'. Empty string if none."""
    parts, rest = [], word
    for inventory in (PREPOSITIONS, VERB_PREFIXES):
        for p in inventory:
            if rest.startswith(p) and len(rest) - len(p) >= MIN_STEM:
                parts.append(p)
                rest = rest[len(p) :]
                break
    return "+".join(parts)


def _suffix(word):
    for s in SUFFIX_TAILS:
        if word.endswith(s) and len(word) - len(s) >= MIN_STEM:
            return s
    return ""


@lru_cache(maxsize=1)
def _analyzer():
    """amharic-morph's lexicon and verb stems, loaded once."""
    import amharic_morph
    from amharic_morph import lexicon_builder

    path = os.path.join(
        os.path.dirname(amharic_morph.__file__), "lexicon", "lexicon.json"
    )
    with open(path, encoding="utf-8") as f:
        lexicon = lexicon_builder.lexicon_index(json.load(f))
    return lexicon, _m.verb_stems(lexicon)


@lru_cache(maxsize=200_000)
def unk_class(word, mode):
    """The unknown-word class of a word under the given mode."""
    if mode == "single":
        return UNK
    if _DIGIT.search(word):
        return "<UNK|num>"
    if " " in word:
        return "<UNK|mw>"

    pre = _prefix(word) if mode in ("prefix", "prefix+suffix", "morph") else ""
    suf = _suffix(word) if mode in ("suffix", "prefix+suffix", "morph") else ""

    category = ""
    if mode == "morph":
        lexicon, stems = _analyzer()
        seg = _m.segment_word(word, lexicon, stems=stems)
        if seg.known and seg.category:
            # The analyzer confirmed the stem: trust its affixes completely,
            # including "no prefix" (ልማትና: stem ልማት, the ል is not a prefix).
            category = seg.category
            pre = "+".join(seg.prefixes)
            suf = seg.suffixes[-1] if seg.suffixes else ""

    fields = [
        f
        for f in (category, f"pre={pre}" if pre else "", f"suf={suf}" if suf else "")
        if f
    ]
    return "<UNK|" + "|".join(fields) + ">" if fields else UNK
