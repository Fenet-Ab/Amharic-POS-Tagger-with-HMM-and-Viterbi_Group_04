import re

from amharic_morph.normalizer import normalize as _am_normalize
from amharic_morph.punctuation import normalize_punctuation as _am_punctuation

from src import config

# Quotes and brackets: WIC always gives them their own PUNC token.
_QUOTE_BRACKET = re.compile(r'([“”«»"()\[\]])')

# A slash is split off only at the edge of a word ("/ዩኒየን/").
# Inside a word it stays: ፍ/ቤት (court), መ/ቤት (office), 26/1993 (date).
_EDGE_SLASH = re.compile(r"(?:(?<=\s)|^)/|/(?=\s|$)")

_SPACES = re.compile(r"\s+")

# Punctuation that never occurs in WIC, mapped to WIC's own convention so the
# model does not treat it as an unknown word. WIC contains no ( ) [ ] or ?,
# so this changes nothing in WIC; it only affects raw text (CLI, GPAC).
#   ( ) [ ]  ->  /     WIC writes parentheses as /.../
#   ?        ->  ።     both sentence-final; WIC (news) has no questions
_TO_WIC_PUNCT = str.maketrans({"(": "/", ")": "/", "[": "/", "]": "/", "?": "።"})


def normalize_word(word: str) -> str:
    """
    Normalize one gold token from WIC.

    Collapses internal whitespace (multi-word tokens such as "በአዲስ አበባ"
    are kept whole, as the annotators intended) and, if enabled in
    config, unifies homophone letters.

    >>> normalize_word("ሐሙስ")
    'ሀሙስ'
    >>> normalize_word("በአዲስ   አበባ")
    'በአዲስ አበባ'
    """
    word = _SPACES.sub(" ", word).strip()
    if config.NORMALIZE:
        word = _am_normalize(word)
    return word


def tokenize_raw(text: str) -> list[str]:
    """
    Cut raw Amharic text into WIC-style tokens.

    Steps:
      1. normalize homophone letters (amharic-morph layer 0)
      2. separate Ethiopic punctuation ። ፣ ፤ ? ! and turn ፡፡ into ።
         (amharic-morph layer 3)
      3. separate quotes, brackets and word-edge slashes (WIC convention)
      4. map punctuation WIC never uses to WIC's form: ( ) [ ] -> /,  ? -> ።
      5. split on whitespace

    >>> tokenize_raw('ድርጅቱ "ቦዲጋርድ" የተባለ ፊልም አሳየ።')
    ['ድርጅቱ', '"', 'ቦዲጋርድ', '"', 'የተባለ', 'ፊልም', 'አሳየ', '።']
    >>> tokenize_raw("ፍ/ቤቱ 50ሺ ብር ቀጣ፤ ሐሙስ ደረሰ፡፡")
    ['ፍ/ቤቱ', '50ሺ', 'ብር', 'ቀጣ', '፤', 'ሀሙስ', 'ደረሰ', '።']
    >>> tokenize_raw("ድርጅት(ዩኔስኮ) ደረሳችሁ?")
    ['ድርጅት', '/', 'ዩኔስኮ', '/', 'ደረሳችሁ', '።']
    """
    if config.NORMALIZE:
        text = _am_normalize(text)
    text = _am_punctuation(text)
    text = _QUOTE_BRACKET.sub(r" \1 ", text)  # brackets become separate tokens first
    text = _EDGE_SLASH.sub(" / ", text)
    text = text.translate(_TO_WIC_PUNCT)  # then take WIC's form
    return text.split()
