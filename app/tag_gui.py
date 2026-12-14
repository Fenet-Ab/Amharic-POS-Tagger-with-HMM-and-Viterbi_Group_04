import html
import sys
from pathlib import Path

# Let "streamlit run app/tag_gui.py" find the src package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import config
from src.tagger import TAG_DESCRIPTIONS, load_model, tag_text

# One colour per tag family, so the word classes are easy to see.
FAMILY_COLOURS = {
    "N": "#dbeafe",
    "V": "#dcfce7",
    "ADJ": "#fef3c7",
    "PRON": "#fce7f3",
    "NUM": "#ede9fe",
    "ADV": "#ffedd5",
    "PREP": "#e0f2fe",
    "CONJ": "#f1f5f9",
    "AUX": "#d1fae5",
    "PUNC": "#f3f4f6",
    "INT": "#fee2e2",
    "UNC": "#fee2e2",
}
EXAMPLE = "ኩባንያው ዘንድሮ 10 ሺ ቶን ማዳበሪያ ያመርታል። ጠቅላይ ሚኒስትሩ ሐሙስ በአዲስ አበባ ስብሰባ አካሄዱ።"


def family(tag):
    for prefix in (
        "PRON",
        "NUM",
        "PREP",
        "CONJ",
        "PUNC",
        "ADJ",
        "ADV",
        "AUX",
        "INT",
        "UNC",
    ):
        if tag.startswith(prefix):
            return prefix
    return tag[0] if tag[0] in "NV" else tag


MODEL_DIRS = {
    "HMM (single <UNK>)": config.MODELS_DIR,
    "HMM + affix classes (extension)": config.MODELS_EXT_DIR,
}


@st.cache_resource
def get_model(name):
    return load_model(MODEL_DIRS[name])


def chip(word, tag, unknown):
    colour = FAMILY_COLOURS.get(family(tag), "#f3f4f6")
    border = "2px dashed #b91c1c" if unknown else "1px solid #cbd5e1"
    title = html.escape(
        TAG_DESCRIPTIONS.get(tag, tag) + (" (unseen in training)" if unknown else "")
    )
    return (
        f'<span title="{title}" style="display:inline-block;margin:4px;padding:6px 10px;'
        f'border-radius:8px;background:{colour};border:{border};text-align:center;">'
        f'<span style="font-size:1.25rem;">{html.escape(word)}</span><br>'
        f'<span style="font-size:0.75rem;font-family:monospace;color:#334155;">{tag}</span></span>'
    )


def main():
    st.set_page_config(page_title="Amharic POS Tagger", page_icon="🏷️", layout="wide")
    st.title("Amharic POS Tagger")
    st.caption("First-order HMM with Viterbi decoding, trained on the WIC corpus.")

    available = [n for n, d in MODEL_DIRS.items() if (d / "params.npz").exists()]
    with st.sidebar:
        st.subheader("Model")
        name = st.radio("Tagger", available, label_visibility="collapsed")
        hmm = get_model(name)
        st.write(
            f"Tags: **{len(hmm.tags)}**  \nKnown words: **{len(hmm.vocab):,}**  \n"
            f"Unknown-word classes: **{len(hmm.unk_classes)}**  \n"
            f"Smoothing α: **{hmm.alpha}**  \n`<UNK>` threshold k: **{hmm.k}**"
        )
        st.subheader("Tag set")
        st.dataframe(
            pd.DataFrame(
                {
                    "tag": list(TAG_DESCRIPTIONS),
                    "meaning": list(TAG_DESCRIPTIONS.values()),
                }
            ),
            hide_index=True,
            height=420,
        )

    text = st.text_area("Amharic text", value=EXAMPLE, height=120)
    st.button("Tag", type="primary")  # any interaction reruns the script
    tagged = tag_text(text, hmm)

    if not any(tagged):
        st.info("Enter some Amharic text to tag.")
        return

    n_tokens = sum(len(s) for s in tagged)
    n_unknown = sum(u for s in tagged for _, _, u in s)
    c1, c2, c3 = st.columns(3)
    c1.metric("Sentences", len(tagged))
    c2.metric("Tokens", n_tokens)
    c3.metric("Unseen words", f"{n_unknown} ({100 * n_unknown / n_tokens:.0f}%)")
    st.caption(
        "Words with a dashed red border were never seen in training; their tags are "
        "less reliable. Hover over a word for its tag's meaning."
    )

    for i, sent in enumerate(tagged, 1):
        st.markdown(f"**Sentence {i}**")
        st.markdown("".join(chip(w, t, u) for w, t, u in sent), unsafe_allow_html=True)

    rows = [
        {
            "sentence": i,
            "word": w,
            "tag": t,
            "meaning": TAG_DESCRIPTIONS.get(t, ""),
            "unseen_in_training": u,
        }
        for i, s in enumerate(tagged, 1)
        for w, t, u in s
    ]
    df = pd.DataFrame(rows)
    with st.expander("Table view"):
        st.dataframe(df, hide_index=True, width="stretch")
    st.download_button(
        "Download as TSV",
        df.to_csv(sep="\t", index=False).encode("utf-8"),
        file_name="tagged.tsv",
        mime="text/tab-separated-values",
    )


if __name__ == "__main__":
    from streamlit.runtime import exists as running_in_streamlit

    if not running_in_streamlit():
        # Started with plain "python": Streamlit would run silently and exit.
        sys.exit(
            "This is a Streamlit app. Start it with:\n    streamlit run app/tag_gui.py"
        )
main()
