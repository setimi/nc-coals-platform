"""Arabic & French preprocessing and dual-stream representation (S_raw / S_clean).

Supports the four controlled configurations from the ABTE/NC-COALS methodology:
  - P0: Tokenizer-only baseline (no normalization, no stopword removal)
  - P1: Orthographic normalization (Arabic diacritics/alef/yaa + optional Step 1 unification)
  - P2: P1 normalization + full stopword removal
  - P5: P1 normalization + selective high-frequency stopword removal
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Dict, List, Set, Tuple

import regex

from .demo_data import STOPWORDS_FULL, STOPWORDS_RESTRICTED

AR_TOKEN = regex.compile(
    r"\p{Script=Arabic}+[\p{M}]*|[\p{Script=Latin}\p{M}]+(?:[’\x27-][\p{Script=Latin}\p{M}]+)*|\p{N}+",
    regex.UNICODE,
)
FR_TOKEN = regex.compile(
    r"\p{L}[\p{L}\p{M}]*(?:[’'][\p{L}\p{M}]+)*(?:-[\p{L}\p{M}]+)*|\p{N}+",
    regex.UNICODE,
)
DIAC_RE = regex.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
AR_BASE_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"})
AR_UNIFIED_MAP = str.maketrans({"ة": "ه", "ئ": "ي", "ؤ": "و"})


def normalize_ar(word: str, unified: bool = False) -> str:
    """Deterministic Arabic normalization matching P1 (and optional Step 1 unification)."""
    out = DIAC_RE.sub("", unicodedata.normalize("NFKC", word)).translate(AR_BASE_MAP)
    if unified:
        out = out.translate(AR_UNIFIED_MAP)
    return out


def normalize_fr(word: str) -> str:
    """Deterministic French normalization matching P1."""
    return unicodedata.normalize("NFC", word).casefold().replace("’", "'")


def tokenize(text: str, lang: str) -> List[str]:
    pattern = AR_TOKEN if lang == "ar" else FR_TOKEN
    return [w for w in pattern.findall(text) if any(ch.isalpha() for ch in w)]


def normalize_token(word: str, lang: str, mode: str, unified_ar: bool = True) -> str:
    if mode == "P0":
        return word
    if lang == "ar":
        return normalize_ar(word, unified=unified_ar)
    return normalize_fr(word)


def get_stopwords(lang: str, mode: str, unified_ar: bool = True) -> Set[str]:
    raw_set = STOPWORDS_RESTRICTED[lang] if mode == "P5" else STOPWORDS_FULL[lang]
    if lang == "ar":
        return {normalize_ar(w, unified=unified_ar) for w in raw_set}
    return {normalize_fr(w) for w in raw_set}


def build_dual_streams(
    text: str,
    lang: str,
    mode: str = "P1",
    unified_ar: bool = True,
) -> Dict[str, object]:
    """Build dual-stream token sequences and surface recovery maps.

    Returns:
        - raw_surface_lines: original alphabetic tokens per line
        - s_raw: normalized token lines preserving grammatical order & prepositions
        - s_clean: stopword-collapsed normalized lines for gapped MWE counting
        - s_coals: token stream fed into the COALS co-occurrence matrix according to `mode`
        - surface_map: normalized key -> most frequent authentic surface string
        - stop_full / stop_active: normalized stopword sets
        - stats: token & type counts
    """
    lines = [line for line in text.splitlines() if line.strip()]
    stop_full = get_stopwords(lang, "P2", unified_ar=unified_ar)
    stop_active = get_stopwords(lang, mode, unified_ar=unified_ar)
    strip_for_coals = mode in ("P2", "P5")

    raw_surface_lines: List[List[str]] = []
    s_raw: List[List[str]] = []
    s_clean: List[List[str]] = []
    s_coals: List[List[str]] = []

    surface_freq: Dict[str, Counter] = {}
    norm_changes = 0
    removed_stops = 0
    total_input = 0

    for line in lines:
        toks = tokenize(line, lang)
        if not toks:
            continue
        raw_norm: List[str] = []
        clean_norm: List[str] = []
        coals_norm: List[str] = []

        for w in toks:
            total_input += 1
            n = normalize_token(w, lang, mode="P0" if mode == "P0" else "P1", unified_ar=unified_ar)
            n_cmp = normalize_token(w, lang, mode="P1", unified_ar=unified_ar)
            if n != w:
                norm_changes += 1

            raw_norm.append(n)
            surface_freq.setdefault(n, Counter())[w] += 1

            if n_cmp not in stop_full:
                clean_norm.append(n)

            if strip_for_coals and n_cmp in stop_active:
                removed_stops += 1
            else:
                coals_norm.append(n)

        if raw_norm:
            raw_surface_lines.append(toks)
            s_raw.append(raw_norm)
        if clean_norm:
            s_clean.append(clean_norm)
        if coals_norm:
            s_coals.append(coals_norm)

    surface_map = {k: cnt.most_common(1)[0][0] for k, cnt in surface_freq.items()}
    unique_raw = {w for line in raw_surface_lines for w in line}
    unique_coals = {w for line in s_coals for w in line}

    return {
        "raw_surface_lines": raw_surface_lines,
        "s_raw": s_raw,
        "s_clean": s_clean,
        "s_coals": s_coals,
        "surface_map": surface_map,
        "stop_full": stop_full,
        "stop_active": stop_active,
        "stats": {
            "input_lines": len(lines),
            "nonempty_lines": len(s_raw),
            "input_tokens": total_input,
            "coals_tokens": sum(len(x) for x in s_coals),
            "clean_tokens": sum(len(x) for x in s_clean),
            "removed_stopwords": removed_stops,
            "normalization_changes": norm_changes,
            "unique_raw_types": len(unique_raw),
            "unique_coals_types": len(unique_coals),
        },
    }
