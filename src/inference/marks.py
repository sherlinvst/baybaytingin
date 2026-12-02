import re

import numpy as np

VOWEL_CLASSES = ("a", "e_i", "o_u")
ABOVE_MAX_DY = 0.3        
BODY_BAND = (0.3, 0.78)     
CIRCULAR_MIN = 0.84        

_FAMILY = re.compile(r"^(ng|[bdghklmnpstwy])")


def family(label):
    if label in VOWEL_CLASSES:
        return label
    m = _FAMILY.match(label)
    return m.group(1) if m else label


def usable(mark):
    return not (BODY_BAND[0] <= mark["dy"] < BODY_BAND[1])


def classify_mark(mark):
    if mark["dy"] < ABOVE_MAX_DY:
        return "above"
    return "below" if mark["circularity"] >= CIRCULAR_MIN else "cross"


def resolve_label(labels, probs, marks):
    probs = np.asarray(probs, dtype=float)
    top = labels[int(np.argmax(probs))]
    fam_prob = {}
    for lb, p in zip(labels, probs):
        fam_prob[family(lb)] = fam_prob.get(family(lb), 0.0) + float(p)
    fam = max(fam_prob, key=fam_prob.get)
    marks = [m for m in marks if usable(m)]
    if fam in VOWEL_CLASSES:                       
        final = fam
    elif marks:
        kind = classify_mark(max(marks, key=lambda m: m["area"]))
        final = {"cross": fam, "above": f"{fam}e_{fam}i", "below": f"{fam}o_{fam}u"}[kind]
    else:                                         
        members = [(float(p), lb) for lb, p in zip(labels, probs) if family(lb) == fam]
        final = max(members)[1]
    return final, fam_prob[fam], final != top