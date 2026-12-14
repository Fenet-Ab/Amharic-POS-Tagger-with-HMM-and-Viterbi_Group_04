import argparse
import sys

from src import config
from src.tagger import TAG_DESCRIPTIONS, load_model, tag_text


def show(tagged, table=False):
    for sent in tagged:
        if table:
            for w, t, unk in sent:
                print(
                    f"{w}\t{t}\t{'unknown' if unk else ''}\t{TAG_DESCRIPTIONS.get(t, '')}"
                )
            print()
        else:
            print(" ".join(f"{w}/{t}{'*' if unk else ''}" for w, t, unk in sent))


def main():
    parser = argparse.ArgumentParser(
        description="HMM + Viterbi POS tagger for Amharic."
    )
    parser.add_argument(
        "text", nargs="?", help="text to tag (omit for interactive mode)"
    )
    parser.add_argument("--file", help="tag the contents of a UTF-8 text file")
    parser.add_argument(
        "--table", action="store_true", help="one token per line with tag meaning"
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="use the extended model (affix-based unknown-word classes)",
    )
    args = parser.parse_args()

    if args.extended:
        if not (config.MODELS_EXT_DIR / "params.npz").exists():
            sys.exit("error: extended model not found; run: python -m src.extension")
        hmm = load_model(config.MODELS_EXT_DIR)
    else:
        hmm = load_model()

    if args.file:
        try:
            with open(args.file, encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError:
            sys.exit(f"error: file not found: {args.file}")
        except UnicodeDecodeError:
            sys.exit(f"error: {args.file} is not UTF-8 text")
        show(tag_text(text, hmm), args.table)
    elif args.text:
        show(tag_text(args.text, hmm), args.table)
    else:
        print(
            "Amharic POS tagger. Type a sentence and press Enter (empty line or Ctrl+D quits)."
        )
        print("* marks words unseen in training.\n")
        for line in sys.stdin:
            if not line.strip():
                break
            show(tag_text(line, hmm), args.table)
            print()


if __name__ == "__main__":
    main()
