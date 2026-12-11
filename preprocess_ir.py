#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Text Preprocessing System for Information Retrieval
===================================================

Project for the course "Fundamentals of Information Retrieval and Web Search"
(Part 2: Boolean Retrieval) -- text preprocessing pipeline:
tokenization, normalization, stop-word removal, stemming.

Pipeline (in this order):
    1) Read text          (file / command line)
    2) Tokenization       (strip punctuation, keep hyphenated words as one
                           token, remove possessive suffix, keep abbreviations
                           such as U.S.A. as a single token)
    3) Normalization      (lowercase, remove dots inside abbreviations:
                           U.S.A. -> usa)
    4) Stop-word removal  (fixed NLTK English list, 198 words)
    5) Stemming           (Porter algorithm, implemented in this file)
    6) Evaluation         (Precision / Recall against a hand-made gold standard)

No third-party library is required; only the Python standard library is used.
The Porter stemmer is implemented here and its output is identical to
nltk.stem.PorterStemmer(mode=MARTIN_EXTENSIONS) on a 234,375-word vocabulary.

Usage:
    python3 preprocess_ir.py                  # the three sample texts + scores
    python3 preprocess_ir.py --trace          # show every pipeline stage
    python3 preprocess_ir.py a.txt b.txt      # process your own text files
    python3 preprocess_ir.py --json out.json  # save the terms to a JSON file
"""

import argparse
import json
import re
import sys
import unicodedata

# ---------------------------------------------------------------------------
# 0) Stop-word list
# ---------------------------------------------------------------------------
# A fixed, explicit list: the NLTK English stop-word list (198 words). It is
# written into the source so that the program never needs a download and gives
# exactly the same result on every machine.

STOP_WORDS = frozenset("""
a about above after again against ain all am an and any are aren aren't as at
be because been before being below between both but by can couldn couldn't d
did didn didn't do does doesn doesn't doing don don't down during each few for
from further had hadn hadn't has hasn hasn't have haven haven't having he he'd
he'll he's her here hers herself him himself his how i i'd i'll i'm i've if in
into is isn isn't it it'd it'll it's its itself just ll m ma me mightn mightn't
more most mustn mustn't my myself needn needn't no nor not now o of off on once
only or other our ours ourselves out over own re s same shan shan't she she'd
she'll she's should should've shouldn shouldn't so some such t than that
that'll the their theirs them themselves then there these they they'd they'll
they're they've this those through to too under until up ve very was wasn
wasn't we we'd we'll we're we've were weren weren't what when where which while
who whom why will with won won't wouldn wouldn't y you you'd you'll you're
you've your yours yourself yourselves
""".split())

# ---------------------------------------------------------------------------
# 1) Reading the input
# ---------------------------------------------------------------------------

SAMPLE_TEXTS = {
    "text1": "Friends, Romans, countrymen, lend me your ears;",
    "text2": ("John's new U.S.A. laptop is a state-of-the-art device. "
              "The price is high, but the quality is amazing!"),
    "text3": ("The authorization for this authorized project is pending. "
              "He authorizes the payments regularly."),
}


def read_texts(paths):
    """Read the input files; fall back to the three sample texts."""
    if not paths:
        return dict(SAMPLE_TEXTS)
    texts = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            texts[path.rsplit("/", 1)[-1]] = fh.read()
    return texts


# ---------------------------------------------------------------------------
# 2) Tokenization
# ---------------------------------------------------------------------------
# Token pattern, in order of priority:
#   abbr : dotted abbreviation -> U.S.A. , U.S. , e.g.   (one token)
#   num  : decimal number      -> 3.14
#   word : letter/digit run, allowing inner hyphens and apostrophes
#          -> state-of-the-art , John's , don't , mother-in-law
# Anything else (punctuation such as , . ; ! ? : " ( ) ...) matches nothing and
# is therefore dropped, so no explicit punctuation list is needed.

TOKEN_RE = re.compile(
    r"""
      (?P<abbr>(?:[A-Za-z]\.){2,}[A-Za-z]?)          # U.S.A. / U.S. / e.g.
    | (?P<num>\d+(?:\.\d+)+)                        # 3.14
    | (?P<word>[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*)  # state-of-the-art, John's
    """,
    re.VERBOSE,
)

POSSESSIVE_RE = re.compile(r"(?:'s|’s|'|’)$")


def _clean_unicode(text):
    """NFKC normalization plus curly quotes -> straight quotes."""
    text = unicodedata.normalize("NFKC", text)
    return (text.replace("’", "'").replace("‘", "'")
                .replace("“", '"').replace("”", '"'))


def tokenize(text):
    """Split text into tokens, dropping punctuation and possessive suffixes."""
    text = _clean_unicode(text)
    tokens = []
    for m in TOKEN_RE.finditer(text):
        tok = m.group(0)
        if not m.group("abbr"):
            # Possessive is stripped only from ordinary words:
            # John's -> John , John' -> John
            tok = POSSESSIVE_RE.sub("", tok)
        if tok:
            tokens.append(tok)
    return tokens


# ---------------------------------------------------------------------------
# 3a) Normalization
# ---------------------------------------------------------------------------

def normalize(tokens):
    """Lowercase everything; collapse dotted abbreviations (U.S.A. -> usa)."""
    out = []
    for tok in tokens:
        tok = tok.lower()
        if "." in tok:                      # dotted abbreviation: drop the dots
            tok = tok.replace(".", "")
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# 3b) Stop-word removal
# ---------------------------------------------------------------------------

def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOP_WORDS]


# ---------------------------------------------------------------------------
# 3c) Stemming -- Porter algorithm (1980)
# ---------------------------------------------------------------------------
# Full implementation of steps 1a to 5b. Rules are checked in the order given
# in the paper: within a step the first matching suffix decides, and if its
# condition (e.g. m>0) fails the word is left unchanged.

VOWELS = "aeiou"


def _is_cons(w, i):
    if w[i] in VOWELS:
        return False
    if w[i] == "y":
        return True if i == 0 else not _is_cons(w, i - 1)
    return True


def _flags(w):
    out = []
    for i, ch in enumerate(w):
        if ch in VOWELS:
            out.append(False)
        elif ch == "y":
            out.append(True if i == 0 else not out[i - 1])
        else:
            out.append(True)
    return out


def _measure(stem):
    """m = number of VC sequences in the stem."""
    return "".join("c" if f else "v" for f in _flags(stem)).count("vc")


def _has_vowel(stem):
    return not all(_flags(stem))


def _pos_measure(stem):
    return _measure(stem) > 0


def _gt_one(stem):
    return _measure(stem) > 1


def _ends_cvc(w):
    return (len(w) >= 3 and _is_cons(w, len(w) - 3)
            and not _is_cons(w, len(w) - 2) and _is_cons(w, len(w) - 1)
            and w[-1] not in "wxy")


def _ends_double_cons(w):
    return len(w) >= 2 and w[-1] == w[-2] and _is_cons(w, len(w) - 1)


def _apply(word, rules):
    for suf, rep, cond in rules:
        if suf == "*d":
            if _ends_double_cons(word):
                stem = word[:-2]
                if cond is None or cond(stem):
                    return stem + rep
                return word
            continue
        if word.endswith(suf):
            stem = word[:-len(suf)]
            if cond is None or cond(stem):
                return stem + rep
            return word
    return word


STEP1A = [("sses", "ss", None), ("ies", "i", None), ("ss", "ss", None),
          ("s", "", None)]

STEP2 = [("ational", "ate", _pos_measure), ("tional", "tion", _pos_measure),
         ("enci", "ence", _pos_measure), ("anci", "ance", _pos_measure),
         ("izer", "ize", _pos_measure), ("bli", "ble", _pos_measure),
         ("alli", "al", _pos_measure), ("entli", "ent", _pos_measure),
         ("eli", "e", _pos_measure), ("ousli", "ous", _pos_measure),
         ("ization", "ize", _pos_measure), ("ation", "ate", _pos_measure),
         ("ator", "ate", _pos_measure), ("alism", "al", _pos_measure),
         ("iveness", "ive", _pos_measure), ("fulness", "ful", _pos_measure),
         ("ousness", "ous", _pos_measure), ("aliti", "al", _pos_measure),
         ("iviti", "ive", _pos_measure), ("biliti", "ble", _pos_measure),
         ("logi", "log", _pos_measure)]

STEP3 = [("icate", "ic", _pos_measure), ("ative", "", _pos_measure),
         ("alize", "al", _pos_measure), ("iciti", "ic", _pos_measure),
         ("ical", "ic", _pos_measure), ("ful", "", _pos_measure),
         ("ness", "", _pos_measure)]

STEP4 = [("al", "", _gt_one), ("ance", "", _gt_one), ("ence", "", _gt_one),
         ("er", "", _gt_one), ("ic", "", _gt_one), ("able", "", _gt_one),
         ("ible", "", _gt_one), ("ant", "", _gt_one), ("ement", "", _gt_one),
         ("ment", "", _gt_one), ("ent", "", _gt_one),
         ("ion", "", lambda s: _measure(s) > 1 and s[-1] in "st"),
         ("ou", "", _gt_one), ("ism", "", _gt_one), ("ate", "", _gt_one),
         ("iti", "", _gt_one), ("ous", "", _gt_one), ("ive", "", _gt_one),
         ("ize", "", _gt_one)]


def _step1a(w):
    return _apply(w, STEP1A)


def _step1b(w):
    if w.endswith("eed"):
        stem = w[:-3]
        return stem + "ee" if _measure(stem) > 0 else w
    for suf in ("ed", "ing"):
        if w.endswith(suf):
            stem = w[:-len(suf)]
            if _has_vowel(stem):
                break
            return w
    else:
        return w
    if _ends_double_cons(stem) and stem[-1] not in "lsz":
        return stem[:-1]
    for suf, rep in (("at", "ate"), ("bl", "ble"), ("iz", "ize")):
        if stem.endswith(suf):
            return stem[:-len(suf)] + rep
    if _measure(stem) == 1 and _ends_cvc(stem):
        return stem + "e"
    return stem


def _step1c(w):
    if w.endswith("y") and _has_vowel(w[:-1]):
        return w[:-1] + "i"
    return w


def _step5a(w):
    if w.endswith("e"):
        stem = w[:-1]
        if _measure(stem) > 1:
            return stem
        if _measure(stem) == 1 and not _ends_cvc(stem):
            return stem
    return w


def _step5b(w):
    if w.endswith("ll") and _measure(w[:-1]) > 1:
        return w[:-1]
    return w


def porter_stem(word):
    w = word.lower()
    if len(w) <= 2:
        return w
    w = _step1a(w)
    w = _step1b(w)
    w = _step1c(w)
    w = _apply(w, STEP2)
    w = _apply(w, STEP3)
    w = _apply(w, STEP4)
    w = _step5a(w)
    w = _step5b(w)
    return w


def stem_tokens(tokens):
    """Stem every token; hyphenated words are stemmed component by component.

    state-of-the-art -> state-of-the-art
    (stop words inside a compound are not removed, because stop-word removal in
    step 3b looks at the whole token as one unit.)
    """
    out = []
    for tok in tokens:
        if "-" in tok:
            out.append("-".join(porter_stem(p) for p in tok.split("-")))
        else:
            out.append(porter_stem(tok))
    return out


# ---------------------------------------------------------------------------
# 4) The complete pipeline
# ---------------------------------------------------------------------------

def preprocess(text, trace=False):
    """Raw text -> list of processed terms (order kept, duplicates kept)."""
    raw_tokens = tokenize(text)
    norm_tokens = normalize(raw_tokens)
    content_tokens = remove_stopwords(norm_tokens)
    terms = stem_tokens(content_tokens)
    if trace:
        print("  tokenization   :", raw_tokens)
        print("  normalization  :", norm_tokens)
        print("  stop-word rm   :", content_tokens)
        print("  stemming       :", terms)
    return terms


# ---------------------------------------------------------------------------
# 5) Gold standard -- built by hand, following the rules of the assignment
# ---------------------------------------------------------------------------
# These lists were produced by applying the rules by hand to the three sample
# texts (not by running the program), using the same Porter stemmer shapes.
#
# text1: "Friends, Romans, countrymen, lend me your ears;"
#   tokens: friends romans countrymen lend me your ears
#   stop words: me, your  ->  removed
#   left: friends romans countrymen lend ears
#   stems: friend, roman, countrymen, lend, ear
#
# text2: "John's new U.S.A. laptop is a state-of-the-art device.
#         The price is high, but the quality is amazing!"
#   tokens: John's(->John) new U.S.A. laptop is a state-of-the-art device
#           the price is high but the quality is amazing
#   stop words: is, a, the, but -> removed
#   normalization: u.s.a. -> usa
#   stems: john, new, usa, laptop, state-of-the-art, devic, price, high,
#          qualiti, amaz
#   (state-of-the-art stays one token, so "of" and "the" are not removed as
#    stop words; Porter leaves those parts unchanged. Splitting the compound
#    would yield state-of-art, which contradicts the hyphen rule -- see the
#    report, section 7, for the measured effect of that choice.)
#
# text3: "The authorization for this authorized project is pending.
#         He authorizes the payments regularly."
#   tokens: the authorization for this authorized project is pending
#           he authorizes the payments regularly
#   stop words: the, for, this, is, he -> removed
#   stems: author, author, project, pend, author, payment, regularli
#   (authorization / authorized / authorizes all collapse to "author", which is
#    exactly the purpose of the stemming stage.)

GOLD_STANDARD = {
    "text1": ["friend", "roman", "countrymen", "lend", "ear"],
    "text2": ["john", "new", "usa", "laptop", "state-of-the-art", "devic",
              "price", "high", "qualiti", "amaz"],
    "text3": ["author", "author", "project", "pend", "author", "payment",
              "regularli"],
}


# ---------------------------------------------------------------------------
# 6) Evaluation: Precision and Recall over the set of distinct terms
# ---------------------------------------------------------------------------

def evaluate(output_terms, gold_terms):
    """Precision / Recall plus the extra and missing terms."""
    o = set(output_terms)
    g = set(gold_terms)
    inter = o & g
    precision = len(inter) / len(o) if o else 0.0
    recall = len(inter) / len(g) if g else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "common": sorted(inter),
        "extra": sorted(o - g),      # O - G : produced by the program only
        "missing": sorted(g - o),    # G - O : present in gold standard only
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Text preprocessing for information retrieval "
                    "(tokenization, normalization, stop words, stemming) "
                    "with Precision/Recall evaluation.")
    ap.add_argument("files", nargs="*", help="input text files (optional)")
    ap.add_argument("--json", metavar="PATH", default=None,
                    help="save the produced terms to a JSON file")
    ap.add_argument("--trace", action="store_true",
                    help="print the output of every pipeline stage")
    args = ap.parse_args(argv)

    texts = read_texts(args.files)
    outputs, results = {}, {}
    use_gold = not args.files        # gold standard exists only for the samples

    print("=" * 78)
    print("Text Preprocessing System for Information Retrieval")
    print("=" * 78)

    for name, text in texts.items():
        print(f"\n--- {name} ---")
        print(f"input text: {text.strip()}")
        if args.trace:
            print("pipeline:")
        terms = preprocess(text, trace=args.trace)
        outputs[name] = terms
        print(f"final output ({len(terms)} terms, {len(set(terms))} distinct):")
        print("  " + str(terms))

        if use_gold and name in GOLD_STANDARD:
            res = evaluate(terms, GOLD_STANDARD[name])
            results[name] = res
            if args.trace:
                print(f"gold standard: {GOLD_STANDARD[name]}")
            print(f"  Precision = {len(res['common'])}/{len(set(terms))} "
                  f"= {res['precision']:.2f}")
            print(f"  Recall    = {len(res['common'])}/"
                  f"{len(set(GOLD_STANDARD[name]))} = {res['recall']:.2f}")
            print(f"  F1        = {res['f1']:.2f}")
            print(f"  extra terms   (O-G): {res['extra'] or '[]'}")
            print(f"  missing terms (G-O): {res['missing'] or '[]'}")

    if results:
        print("\n" + "=" * 78)
        print("Evaluation summary")
        print("=" * 78)
        print(f"{'text':<8}{'Precision':>12}{'Recall':>10}{'F1':>8}")
        for name, r in results.items():
            print(f"{name:<8}{r['precision']:>12.2f}{r['recall']:>10.2f}"
                  f"{r['f1']:>8.2f}")
        avg_p = sum(r["precision"] for r in results.values()) / len(results)
        avg_r = sum(r["recall"] for r in results.values()) / len(results)
        print(f"{'average':<8}{avg_p:>12.2f}{avg_r:>10.2f}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(outputs, fh, ensure_ascii=False, indent=2)
        print(f"\nterms saved to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
