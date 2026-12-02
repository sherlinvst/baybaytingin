import os

MIN_CONTRAST = 0.45        
MAX_INK = 0.20           
MAX_SHAPES = 60            
MAX_SIZE_CV = 0.60        
MIN_GLYPH_REL = 0.035     
MAX_GLYPH_REL = 0.50       

CONF_MIN = float(os.environ.get("GATE_CONF", 0.5))     
SHARE_MIN = float(os.environ.get("GATE_SHARE", 0.5))   
MESSAGES = {
    "no_glyphs": "No handwriting was found in this photo. Take a close, well-lit photo of dark ink on plain paper.",
    "low_contrast": "The writing is not dark enough against the paper. Try better light and a darker pen.",
    "too_much_ink": "This does not look like a few lines of handwriting on plain paper. Take a close photo of just the writing.",
    "too_many_shapes": "This does not look like a few lines of handwriting on plain paper. Take a close photo of just the writing.",
    "uneven_shapes": "This does not look like handwriting on plain paper. Take a close photo of just the writing.",
    "writing_too_small": "The writing is too small in the photo. Move closer so it fills the picture.",
    "shape_too_large": "One big dark shape fills the photo. Take a photo of the writing on plain paper.",
    "not_baybayin": "Something was found, but it does not look like Baybayin writing to the model.",
}


def assess_structure(seg):
    s = seg.stats
    if not seg.glyphs:
        return False, "no_glyphs"
    if s["contrast"] < MIN_CONTRAST:
        return False, "low_contrast"
    if s["ink"] > MAX_INK:
        return False, "too_much_ink"
    if s["n_comps"] > MAX_SHAPES:
        return False, "too_many_shapes"
    if s["size_cv"] is not None and s["size_cv"] > MAX_SIZE_CV:
        return False, "uneven_shapes"
    if s["ref_rel"] < MIN_GLYPH_REL:
        return False, "writing_too_small"
    if s["ref_rel"] > MAX_GLYPH_REL:
        return False, "shape_too_large"
    return True, None


def confident_share(glyph_results):
    return sum(g["prob"] >= CONF_MIN for g in glyph_results) / max(len(glyph_results), 1)


def assess_confidence(glyph_results):
    if confident_share(glyph_results) < SHARE_MIN:
        return False, "not_baybayin"
    return True, None
