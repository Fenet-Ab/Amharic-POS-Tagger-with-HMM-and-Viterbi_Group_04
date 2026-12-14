from src import config
from src.hmm import HMM
from src.tokenizer import tokenize_raw
from src.viterbi import viterbi

# WIC tag set (Demeke & Getachew 2006), for display.
TAG_DESCRIPTIONS = {
    "N": "noun",
    "NP": "noun + preposition",
    "NC": "noun + conjunction",
    "NPC": "noun + preposition + conjunction",
    "V": "verb",
    "VP": "verb + preposition",
    "VC": "verb + conjunction",
    "VPC": "verb + preposition + conjunction",
    "VN": "verbal noun",
    "VREL": "relative verb",
    "AUX": "auxiliary verb",
    "ADJ": "adjective",
    "ADJP": "adjective + preposition",
    "ADJC": "adjective + conjunction",
    "ADJPC": "adjective + preposition + conjunction",
    "PRON": "pronoun",
    "PRONP": "pronoun + preposition",
    "PRONC": "pronoun + conjunction",
    "PRONPC": "pronoun + preposition + conjunction",
    "NUMCR": "cardinal number",
    "NUMOR": "ordinal number",
    "NUMP": "number + preposition",
    "NUMC": "number + conjunction",
    "NUMPC": "number + preposition + conjunction",
    "ADV": "adverb",
    "PREP": "preposition",
    "PREPC": "preposition + conjunction",
    "CONJ": "conjunction",
    "INT": "interjection",
    "PUNC": "punctuation",
    "UNC": "unclassified",
}


def load_model(directory=config.MODELS_DIR):
    """Load the saved pi, A, B (trained once by tune.py / hmm.py)."""
    return HMM.load(directory)


def split_sentences(tokens):
    """Group tokens into sentences, ending each after ። ? or !"""
    sentences, current = [], []
    for tok in tokens:
        current.append(tok)
        if tok in config.SENTENCE_END_TOKENS:
            sentences.append(current)
            current = []
    if current:  # text without a final full stop
        sentences.append(current)
    return sentences


def tag_text(text, hmm):
    """
    Tag raw text.

    Returns a list of sentences; each sentence is a list of
    (word, tag, unknown) where unknown=True means the word was not in the
    training vocabulary and was tagged through <UNK>.
    """
    result = []
    for sent in split_sentences(tokenize_raw(text)):
        tags = viterbi(sent, hmm)
        result.append([(w, t, hmm.is_unknown(w)) for w, t in zip(sent, tags)])
    return result
