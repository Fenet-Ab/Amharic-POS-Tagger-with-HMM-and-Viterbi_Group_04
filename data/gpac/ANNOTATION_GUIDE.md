# GPAC manual annotation guide

Two annotators tag the same 20 GPAC sentences (395 tokens) **independently**.
Their agreement is measured with Cohen's kappa, then disagreements are resolved
into one gold file. That gold file is the Task 6 evaluation set.

## Rules

1. **Work alone.** Do not discuss tags with the other annotator until both sheets are
   finished, and do not look at the model's output (`gpac_auto_tagged.tsv`). Either
   would make the agreement figure meaningless.
2. **One WIC tag per token**, in the `gold_tag` column. Use only the 31 tags below.
3. **Do not change the tokens.** Do not merge, split or correct words, even if a token
   looks wrong (e.g. a lone `የ` caused by a stray space in the source). Tag what is there.
4. **Follow WIC's conventions, not your own grammar preferences.** The model is trained
   on WIC, so the gold tags must mean what WIC's tags mean. When unsure, use the
   examples below; they are the most frequent words for each tag in the training set.
5. **Affixes decide the tag family.** WIC fuses attached prepositions and conjunctions
   into the tag:
   - a preposition prefix (በ-, ለ-, ከ-, የ-, እንደ-, ስለ- ...) adds **P**: `ለዋልታ` NP, `በከፍተኛ` ADJP
   - a conjunction suffix (-ና, -ም) adds **C**: `ልማትና` NC, `ሌሎችም` PRONC
   - both: **PC**: `የገንዘብና` NPC, `በሁለቱም` NUMPC
6. **Punctuation** (`።` `፣` `፤` `"` `/` `!`) is always **PUNC**.
   `/` also stands for brackets: the tokenizer maps `( )` to `/` because that is how WIC writes them.
7. **The calendar abbreviation** `አ.ም` is tagged **N** in WIC (107 of 108 times). GPAC's
   cleaning removed the period, so it appears as two tokens `አ` `ም`: tag **both N**.
8. **Titles** such as `አቶ` (Mr.), `ዶክተር` (Dr.) are **ADJ** in WIC.
9. Use **UNC** only for tokens that fit no category (garbled text, a stray foreign token).
   Do not use it as "not sure".

## How to fill in the sheet

Open your sheet (`gpac_manual_annotator_A.tsv` or `_B.tsv`) in LibreOffice Calc or Excel
as **tab-separated, UTF-8**. Type tags in the `gold_tag` column only, in capitals.
Save it again as tab-separated UTF-8 text with the same name. Then run:

    python -m src.gpac agreement

It checks that every token has a valid tag and reports kappa.

## Tag set with WIC examples

| Tag | Meaning | WIC examples |
|---|---|---|
| N | noun | ማእከል, ብር, ስራ |
| NP | noun + preposition | ለዋልታ, የልማት, የኢትዮጵያ |
| NC | noun + conjunction | ልማትና, ድርጅቶችና |
| NPC | noun + preposition + conjunction | የገንዘብና, በኢትዮጵያና |
| V | verb | አስታወቀ, ገልጸዋል, ዘግቧል |
| VP | verb + preposition | እንደገለጹት, ሲሆን, በተካሄደው |
| VC | verb + conjunction | አያይዘውም, ሆኖም |
| VPC | verb + preposition + conjunction | ቢሆንም, እንደሆነና |
| VN | verbal noun | መሆኑን, መስጠት, መከላከል |
| VREL | relative verb | የተለያዩ, ያለው, የሚገኙ |
| AUX | auxiliary verb | ነው, ናቸው, ነበር |
| ADJ | adjective (incl. titles) | ከፍተኛ, መንግስታዊ, አቶ, ዶክተር |
| ADJP | adjective + preposition | በከፍተኛ, በአዲስ, በሙሉ |
| ADJC | adjective + conjunction | መንግስታዊና, ነጻና |
| ADJPC | adjective + preposition + conjunction | የጥቃቅንና, በሌሎችም |
| PRON | pronoun | ይህ, ሌሎች, አንዳንድ, እኔ |
| PRONP | pronoun + preposition | ከዚህ, በዚሁ, እንዲሁም |
| PRONC | pronoun + conjunction | ሌሎችም, ይህም, ሁሉንም |
| PRONPC | pronoun + preposition + conjunction | በዚህም, ለዚህም |
| NUMCR | cardinal number | አንድ, ሺ, ሚሊየን, 8 |
| NUMOR | ordinal number | 2ኛ, ሁለተኛ |
| NUMP | number + preposition | በመቶ, በአንድ, በሁለት |
| NUMC | number + conjunction | አንድም, ሁለቱም |
| NUMPC | number + preposition + conjunction | በሁለቱም, የሁለቱም |
| ADV | adverb | ዛሬ, ትናንት, ብቻ |
| PREP | preposition (separate word) | ላይ, ወደ, ጋር, ውስጥ |
| PREPC | preposition + conjunction | በኋላም, ላይም |
| CONJ | conjunction | እና, ደግሞ, ግን |
| INT | interjection | (2 tokens in WIC) |
| PUNC | punctuation | ። ፣ ፤ " / |
| UNC | unclassified | (see rule 9) |

WIC itself is not fully consistent (e.g. `በተለይም` appears as ADV, CONJ and UNC).
When the examples conflict, choose the tag a WIC annotator would most often have used,
and write a short note in your group chat so the case can be discussed at adjudication.
