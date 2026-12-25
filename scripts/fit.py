"""Which products answer a question, and has the shop got the thing at all? web/lib/search.js implements the same rule.

`noun` holds, for each product, how well the best of 5,595 other product names matches its picture. A product fits when
the question describes its picture better than that name does, with help from the product's own name. The shop has the
thing when any product fits.
"""
import re
from pathlib import Path

import numpy as np

JS = (Path(__file__).parent.parent / "web/lib/search.js").read_text()
NAME, FIT_NAME, FITS, FITS_VI = (float(re.search(rf"\b{k} = (-?[\d.]+)", JS)[1]) for k in ("NAME", "FIT_NAME", "FITS", "FITS_VI"))


def fitting(image, name, noun, english=True):
    """image, name: question by product. Returns the ranking score, the fit of each product, and whether the shop has it."""
    fit = image - noun + FIT_NAME * (name - 0.8)
    return image + NAME * name, fit, fit.max(-1) >= (FITS if english else FITS_VI)
