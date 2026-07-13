from __future__ import annotations

import re
import unicodedata

LETTER_CONFUSABLES = str.maketrans(
    {
        "a": "а",
        "c": "с",
        "e": "е",
        "h": "н",
        "k": "к",
        "m": "м",
        "o": "о",
        "p": "р",
        "t": "т",
        "x": "х",
        "y": "у",
        "b": "в",
    }
)

# Conservative replacements backed by Unicode confusables data.
# We only normalize characters that share an official visual-confusable
# cluster with the target Russian letter closely enough to be safe in OCR
# title matching.
CYRILLIC_VISUAL_TO_RUSSIAN = str.maketrans(
    {
        "ѝ": "й",
        "ҽ": "е",
        "ү": "у",
    }
)

DIGIT_CONFUSABLES = str.maketrans(
    {
        "0": "о",
        "3": "з",
        "6": "б",
    }
)


def normalize_text(text: str, *, translate_digits: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.translate(LETTER_CONFUSABLES)
    text = text.translate(CYRILLIC_VISUAL_TO_RUSSIAN)
    if translate_digits:
        text = text.translate(DIGIT_CONFUSABLES)
    text = text.replace("ё", "е")
    text = re.sub(r"[^0-9a-z\u0400-\u052f\u2de0-\u2dff\ua640-\ua69f\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compact_text(text: str) -> str:
    return re.sub(r"[\s-]+", "", text)


def build_text_variants(text: str) -> set[str]:
    variants: set[str] = set()

    for translate_digits in (False, True):
        normalized = normalize_text(text, translate_digits=translate_digits)
        if not normalized:
            continue
        variants.add(normalized)
        variants.add(compact_text(normalized))

    return {variant for variant in variants if variant}
