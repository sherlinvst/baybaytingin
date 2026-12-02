"""Turn predicted class labels into Latin text by joining the syllables together.

Class labels look like:  a | e_i | o_u | ba | be_bi | bo_bu | b (consonant alone) | nga | ngo_ngu ...
A label with an underscore (e_i, be_bi, bo_bu, ...) is ONE Baybayin character that can be read
two ways, because the script does not tell e from i or o from u.
"""

# Spelling of the two-way glyphs. "x_y": x = how the e/i glyph is written (e or i), y = how the o/u glyph is written (o or u).
AMBIGUOUS_CHOICES = ("i_u", "e_o", "i_o", "e_u", "both")


def options(label):
    """'be_bi' -> ['be', 'bi'];  'ba' -> ['ba'];  'b' -> ['b']."""
    return label.split("_") if "_" in label else [label]


def is_ambiguous(label):
    return "_" in label


def syllable(label, ambiguous="i_u"):
    if ambiguous not in AMBIGUOUS_CHOICES:
        raise ValueError(f"ambiguous must be one of {AMBIGUOUS_CHOICES}")
    opts = options(label)
    if len(opts) == 1:
        return opts[0]
    if ambiguous == "both":
        return "[" + "/".join(opts) + "]"
    for_ei, for_ou = ambiguous.split("_")
    wanted = for_ei if opts[0].endswith("e") else for_ou     # 'be'/'bi' belong to the e/i glyphs, 'bo'/'bu' to the o/u glyphs
    return next(o for o in opts if o.endswith(wanted))


def word_text(labels, ambiguous="i_u"):
    """Stick the glyphs of one word together."""
    return "".join(syllable(lb, ambiguous) for lb in labels)


def text_from_layout(lines, ambiguous="i_u"):
    """lines = list of lines; each line = list of words; each word = list of labels."""
    return "\n".join(" ".join(word_text(w, ambiguous) for w in line) for line in lines)


# ---------------------------------------------------------------------------------------
# Latin text -> class labels (used to score the pipeline against known answers)
# ---------------------------------------------------------------------------------------
import re

_TOKEN = re.compile(r"(ng|[bdghklmnprstwy])([aeiou])?|([aeiou])")
_LONE = {"a": "a", "e": "e_i", "i": "e_i", "o": "o_u", "u": "o_u"}


def word_to_labels(word):
    """'sampung' -> ['sa', 'm', 'po_pu', 'ng'].  Syllables map to the class names the CNN uses.
    e/i share a class, o/u share a class, and r is written with the d glyph."""
    word = word.lower()
    labels, covered = [], 0
    for m in _TOKEN.finditer(word):
        c, v, lone = m.groups()
        covered += len(m.group(0))
        if lone:
            labels.append(_LONE[lone]); continue
        c = "d" if c == "r" else c
        if v is None:
            labels.append(c)                       # consonant alone (virama / cross)
        elif v == "a":
            labels.append(c + "a")
        elif v in "ei":
            labels.append(f"{c}e_{c}i")
        else:
            labels.append(f"{c}o_{c}u")
    if covered != len(word):
        raise ValueError(f"Cannot convert '{word}': it contains letters Baybayin here has no class for")
    return labels


def text_to_labels(text):
    """'dito ang' -> [['di'...], [...]]  (one list of labels per word)"""
    return [word_to_labels(w) for w in text.split()]
